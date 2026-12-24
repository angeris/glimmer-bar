"""Exercise the local API with the pinned template and tokenizer, without model weights."""
import asyncio
import json
import time
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2
import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

import glp
import serve
from glimmer import REPO, TARGET_REV


def local(name):
    return hf_hub_download(REPO, name, revision=TARGET_REV, local_files_only=True)


def encode(text):
    return serve.tokenizer.encode(text, add_special_tokens=False).ids


async def check(folder):
    serve.IDLE = folder / "idle.json"
    serve.LIMITS = folder / "limits.json"
    serve.tokenizer = Tokenizer.from_file(local("tokenizer.json")).compile()
    serve.template = serve.chat_template(Path(local("chat_template.jinja")).read_text())
    serve.prefix = {"file": folder / "system.safetensors"}
    serve.load = lambda **kw: mx.array([1, 2])
    prompts = []
    profiles = []

    chat = serve.Chat(messages=[{"role": "tool", "content": "one\ntwo"}])
    assert list(serve.patch_sources(chat, serve.tokenizer)) == [
        encode(" one\n two"),
        encode("-one\n-two"),
        encode("+one\n+two"),
    ]

    chat = serve.Chat(messages=[
        {"role": "system", "content": "system line 1\nsystem line 2"},
        {"role": "tool", "content": [
            {"type": "text", "text": "a"},
            {"type": "text", "text": "\nb"},
        ]},
    ])
    sources = list(serve.patch_sources(chat, serve.tokenizer))
    assert sources == [
        encode(" a\n b"),
        encode("-a\n-b"),
        encode("+a\n+b"),
    ]

    def generate(w, d, ids, temperature, *, prefix, shared, **kw):
        assert callable(kw["patch_sources"])
        prompts.append((ids, shared))
        profiles.append(kw["steering"])
        prefix["reused"] = 0
        yield encode(answer + "<|eot|>")

    serve.generate = generate
    transport = httpx2.ASGITransport(app=serve.app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://localhost") as client:
        async def ask(**fields):
            return await client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "What is 6 times 7?"}], **fields})

        def events(response):
            lines = [line[6:] for line in response.text.splitlines() if line]
            assert lines.pop() == "[DONE]"
            return [json.loads(line) for line in lines]

        answer = "42"
        assert (await ask()).json()["choices"][0]["message"]["content"] == "42"
        assert profiles[-1] is None
        # A synthetic payload exercises installation without gated files or a network.
        source = folder / "fixture.gguf"
        flag = folder / "glp.enabled"
        flag.touch()
        assert (await ask(stream=True)).status_code == 503
        data = bytes(4288) + np.eye(48, 6656, dtype="<f4").tobytes()
        source.write_bytes(data)
        with patch.object(glp, "DIGEST", sha256(data).hexdigest()):
            glp.install(folder, source)
            assert (await ask()).status_code == 200
            vectors = profiles[-1]
            assert list(vectors) == list(range(4, 52))
            assert vectors[4][0].item() == 1 and vectors[51][47].item() == 1
            path = folder / glp.FILENAME
            assert path.stat().st_mode & 0o077 == 0
            path.write_bytes(data[:-1] + b"x")
            assert (await ask()).status_code == 503
        flag.unlink()
        print("GLP install, toggle and invalid vector PASS")
        await ask(response_format={"type": "text"})
        assert profiles[-1] is None and prompts[0] == prompts[-1]
        schema = {"type": "object", "properties": {"answer": {"type": "integer"}},
                  "required": ["answer"], "additionalProperties": False}
        fmt = {"type": "json_schema", "json_schema": {"name": "result", "schema": schema, "strict": True}}
        answer = '{"answer":42}'
        result = await ask(response_format=fmt)
        assert result.json()["choices"][0]["message"]["content"] == answer
        assert '"answer":{"type":"integer"}' in serve.tokenizer.decode(prompts[-1][0])
        parts = events(await ask(response_format=fmt, stream=True, stream_options={"include_usage": True}))
        assert parts[1]["choices"][0]["delta"]["content"] == answer
        assert parts[-2]["choices"][0]["finish_reason"] == "stop" and parts[-1]["usage"]["completion_tokens"]
        answer = '{"answer":"42"}'
        assert (await ask(response_format=fmt)).status_code == 502
        assert "error" in events(await ask(response_format=fmt, stream=True))[-1]
        assert (await ask(response_format=fmt, max_tokens=1)).json()["choices"][0]["finish_reason"] == "length"
        assert (await ask(response_format={"type": "json_object"})).status_code == 200
        answer = "[]"
        assert (await ask(response_format={"type": "json_object"})).status_code == 502
        ref = {"$defs": {"items": {"type": "array"}}, "$ref": "#/$defs/items"}
        local_schema = {"type": "json_schema", "json_schema": {"schema": ref}}
        assert (await ask(response_format=local_schema)).status_code == 200
        ref["$ref"] = "urn:missing"
        assert (await ask(response_format=local_schema)).status_code == 502
        for bad in ({"type": "json_schema"}, {"type": "json_schema", "json_schema": {"schema": {"type": "bad"}}}):
            assert (await ask(response_format=bad)).status_code == 422
        answer = ' to=self<|message|>working<|eom|><|start|>assistant to=user<|message|>{"answer":42}'
        result = (await ask(response_format=fmt, reasoning_effort="medium")).json()
        msg = result["choices"][0]["message"]
        assert msg["reasoning_content"] == "working" and json.loads(msg["content"]) == {"answer": 42}
        print("Plain, structured, streamed, truncated, invalid and reasoning responses PASS")

        tools = [{"function": {"name": "lookup", "description": " entry" * 8300}}]
        answer = '<atem:function_calls><atem:invoke name="lookup"></atem:invoke></atem:function_calls>'
        checkpoint = None
        for day, effort in enumerate(("off", "low", "medium", "high", "xhigh"), 1):
            with patch("chat.date") as clock:
                clock.today.return_value = date(2026, 1, day)
                result = await ask(tools=tools, tool_choice="required", reasoning_effort=effort, response_format=fmt)
            assert result.json()["choices"][0]["finish_reason"] == "tool_calls"
            ids, shared = prompts[-1]
            text = serve.tokenizer.decode(ids)
            assert text.count("Reasoning strength:") == 1
            assert text.count("Current date:") == 1 and f"2026-01-0{day}" in text
            assert shared > 8192 and "entry" in text and '"answer"' not in serve.tokenizer.decode(ids[:shared])
            if checkpoint is None:
                checkpoint = ids[:8192]
            assert ids[:8192] == checkpoint
        print("Tool calls and exact overnight checkpoint across all efforts PASS")

        assert serve.idle_minutes() == 15
        serve.IDLE.write_text("0")
        serve.idle_timer.cancel()
        serve.check_idle(time.monotonic() - 86400)
        timer = serve.idle_timer
        async with serve.gpu, serve.resident_weights():
            assert timer.cancelled() and serve.idle_timer is None
            serve.IDLE.write_text("1")
            assert serve.weights.cache_info().currsize == 1
        serve.prefix.update(entries=[1], system=2, profile=glp.PROFILE)
        serve.idle_timer.cancel()
        serve.prefix["file"].write_bytes(b"checkpoint")
        serve.check_idle(time.monotonic() - 61)
        assert serve.weights.cache_info().currsize == 0 and list(serve.prefix) == ["file"]
        assert serve.prefix["file"].read_bytes() == b"checkpoint"
        assert (await client.get("/health")).status_code == (await client.get("/v1/models")).status_code == 200
        assert serve.weights.cache_info().currsize == 0
        answer = "42"
        assert (await ask()).status_code == 200 and serve.weights.cache_info().currsize == 1
        serve.idle_timer.cancel()
        print("Idle timeout, Never, active request, unload, discovery and reload PASS")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(check(Path(tmp)))
