"""Local-only chat, one GPU generation at a time."""
import asyncio
import gc
import json
import logging
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import get_args

import mlx.core as mx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from jinja2.sandbox import ImmutableSandboxedEnvironment
from starlette.middleware.trustedhost import TrustedHostMiddleware
from tokenizers import Tokenizer

from chat import Chat, Effort, Reply, prompt
from glimmer import CONTEXT, REPO, TARGET_REV, generate, load, model_path

MODEL = "glimmer-1.5"
LIMITS = Path.home() / "Library/Application Support/Glimmer/limits.json"
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
gpu = asyncio.Lock()
prefix = {"file": Path(__file__).with_name(".run") / "system.safetensors"}


def token_limits():
    # Read once per request so changing the menu doesn't evict the KV cache.
    try:
        settings = json.loads(LIMITS.read_text())
        output, total = settings["output"], settings["total"]
        if type(output) is int and type(total) is int and 0 < output <= total <= CONTEXT:
            return output, total
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return 16384, CONTEXT


@cache
def weights():
    logging.info("Loading Glimmer 1.5 and its assistant...")
    pair = load(), load(draft=True)
    gc.collect()
    return pair


@asynccontextmanager
async def resident_weights():
    # Prevent the same weights being swapped in on every speculative round.
    pair = weights()
    previous = mx.set_wired_limit(mx.get_array_buffer_size(*pair))
    try:
        yield pair
    except asyncio.CancelledError:
        logging.info("Request cancelled")
        raise
    finally:
        mx.set_wired_limit(previous)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/models")
@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [await model_info()]}


@app.get(f"/models/{MODEL}")
@app.get(f"/v1/models/{MODEL}")
async def model_info():
    output, total = token_limits()
    return dict(id=MODEL, name="Glimmer 1.5", object="model", owned_by="meta", created=0,
                context_length=total, max_output_tokens=output, supports_tool_calls=True,
                reasoning_efforts=get_args(Effort), default_reasoning_effort="off")


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def complete(chat: Chat, request: Request):
    try:
        rendered, recipient, tools = prompt(chat, template)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    ids = tokenizer.encode(rendered, add_special_tokens=False).ids
    output, total = token_limits()
    if len(ids) >= total:
        raise HTTPException(400, f"Prompt uses {len(ids)} tokens, leaving no room for a reply in {total} tokens")
    limit = min(chat.max_tokens or output, output, total - len(ids))
    shared = 0
    if tools:
        header = rendered.partition("<|eot|>")[0].split("\n\nReasoning strength:")[0]
        shared = len(tokenizer.encode(header, add_special_tokens=False).ids)
    reply = Reply(tokenizer, recipient, tools, chat.reasoning_effort)
    meta = dict(id="chatcmpl-" + secrets.token_hex(10), model=MODEL, created=int(time.time()))
    count = cached = 0

    async def deltas():
        nonlocal count, cached
        async with gpu, resident_weights() as (target, draft):
            logging.info("Reply budget of %d tokens, effort %s", limit, chat.reasoning_effort)
            for block in generate(target, draft, ids, chat.temperature, prefix=prefix,
                                  tools=bool(tools), thinking=chat.reasoning_effort != "off",
                                  limit=limit, shared=shared):
                if not block:
                    await asyncio.sleep(0.001)
                    if await request.is_disconnected():
                        logging.info("Stopped during prefill")
                        return
                    continue
                if count == 0:
                    cached = prefix["reused"]
                    first = last = time.perf_counter()
                for token in block:
                    delta = reply.step(token)
                    if token not in (200001, 200008):
                        count += 1
                    if delta:
                        yield delta
                    if reply.finish or count == limit:
                        break
                done = reply.finish or count == limit or await request.is_disconnected()
                now = time.perf_counter()
                if done or ("--app" in sys.argv and now - last >= 1):
                    rate = f" at {(count-1)/(now-first):.1f} tok/s" if count > 1 else ""
                    detail = f" ({reply.reasoning} reasoning)" if chat.reasoning_effort != "off" else ""
                    logging.info("%s %d %s%s%s", "Generated" if done else "Generating", count,
                                 "token" if count == 1 else "tokens", detail, rate)
                    last = now
                if done:
                    break
                await asyncio.sleep(0)

    def usage():
        return dict(prompt_tokens=len(ids), prompt_tokens_details={"cached_tokens": cached},
                    completion_tokens=count, completion_tokens_details={"reasoning_tokens": reply.reasoning},
                    total_tokens=len(ids)+count)

    def chunk(delta=None, reason=None):
        data = dict(**meta, object="chat.completion.chunk", choices=[])
        if delta is None:
            data["usage"] = usage()
        else:
            data["choices"].append(dict(index=0, delta=delta, finish_reason=reason))
        return "data: " + json.dumps(data) + "\n\n"

    async def stream():
        yield chunk({"role": "assistant"})
        async for delta in deltas():
            yield chunk(delta)
        yield chunk({}, reply.finish or "length")
        if chat.stream_options and chat.stream_options.get("include_usage"):
            yield chunk()
        yield "data: [DONE]\n\n"

    if chat.stream:
        return StreamingResponse(stream(), media_type="text/event-stream")
    message = dict(role="assistant", content="")
    async for delta in deltas():
        if "tool_calls" in delta:
            call = delta["tool_calls"][0]
            del call["index"]
            message.setdefault("tool_calls", []).append(call)
        else:
            for key, value in delta.items():
                message[key] = message.get(key, "") + value
    choice = dict(index=0, message=message, finish_reason=reply.finish or "length")
    return dict(**meta, object="chat.completion", choices=[choice], usage=usage())


if __name__ == "__main__":
    if "--app" in sys.argv:
        from app_setup import prepare
        prepare()
        prefix["file"] = Path.home() / "Library/Caches/Glimmer/system.safetensors"
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("Glimmer will load on the first chat request.")
    port = int(os.getenv("PORT", 8000))
    mx.set_cache_limit(256 << 20)
    tokenizer = Tokenizer.from_file(model_path(REPO, "tokenizer.json", TARGET_REV)).compile()
    source = Path(model_path(REPO, "chat_template.jinja", TARGET_REV)).read_text()
    # Only Transformers needs these span markers for training.
    env = ImmutableSandboxedEnvironment()
    env.policies["json.dumps_kwargs"] = dict(separators=(",", ":"), ensure_ascii=False)
    template = env.from_string(
        source.replace("{%- generation %}", "").replace("{%- endgeneration %}", ""))
    uvicorn.run(app, host="127.0.0.1", port=port, proxy_headers=False)
