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

import glp
from chat import Chat, Effort, Reply, checked_json, patch_sources, prompt
from glimmer import CONTEXT, REPO, TARGET_REV, generate, load, model_path

MODEL = "glimmer-1.5"
LIMITS = Path.home() / "Library/Application Support/Glimmer/limits.json"
IDLE = LIMITS.with_name("idle.json")
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
gpu = asyncio.Lock()
prefix = {"file": Path(__file__).with_name(".run") / "system.safetensors"}
idle_timer = None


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


def chat_template(source):
    # Only Transformers needs these span markers for training.
    env = ImmutableSandboxedEnvironment()
    env.policies["json.dumps_kwargs"] = dict(separators=(",", ":"), ensure_ascii=False)
    return env.from_string(source.replace("{%- generation %}", "").replace("{%- endgeneration %}", ""))


@cache
def weights():
    logging.info("Loading Glimmer 1.5 and its assistant...")
    pair = load(), load(draft=True)
    gc.collect()
    return pair


def idle_minutes():
    try:
        minutes = json.loads(IDLE.read_text())
        if type(minutes) is int and minutes in (0, 1, 5, 15, 30, 60):
            return minutes
    except (OSError, ValueError):
        pass
    return 15


def check_idle(since):
    # Run on the inference event loop. A new request cancels this callback
    # under the GPU lock. Recheck the menu preference while weights are idle.
    global idle_timer
    minutes = idle_minutes()
    remaining = minutes * 60 - (time.monotonic() - since)
    if not minutes or remaining > 0:
        delay = min(5, remaining) if minutes else 5
        idle_timer = asyncio.get_running_loop().call_later(delay, check_idle, since)
        return
    idle_timer = None
    mx.synchronize()
    weights.cache_clear()
    for key in ("entries", "system", "reused", "profile"):
        prefix.pop(key, None)
    gc.collect()
    mx.clear_cache()
    logging.info("Unloaded idle model")


@asynccontextmanager
async def resident_weights():
    # Prevent the same weights being swapped in on every speculative round.
    global idle_timer
    if idle_timer:
        idle_timer.cancel()
        idle_timer = None
    pair = weights()
    previous = mx.set_wired_limit(mx.get_array_buffer_size(*pair))
    try:
        yield pair
    except asyncio.CancelledError:
        logging.info("Request cancelled")
        raise
    finally:
        mx.set_wired_limit(previous)
        check_idle(time.monotonic())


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
                supported_response_formats=["text", "json_object", "json_schema"],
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
    # Snapshot the switch once. A menu click cannot change a running reply.
    try:
        steering = glp.directions(LIMITS.parent)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "GLP file missing or invalid. Turn off GLP Steering or import the pinned vector.") from exc
    shared = 0
    if tools:
        header = rendered.partition("<|eot|>")[0].rpartition("\n\nCurrent date:")[0]
        # Response schemas can contain request-specific values. Keep them off disk.
        header = header.partition("\n\nIn your final response to the user's latest message")[0]
        shared = len(tokenizer.encode(header, add_special_tokens=False).ids)
    reply = Reply(tokenizer, recipient, tools, chat.reasoning_effort)
    meta = dict(id="chatcmpl-" + secrets.token_hex(10), model=MODEL, created=int(time.time()))
    count = cached = 0
    schema = chat.output_schema

    async def deltas():
        nonlocal count, cached
        content = []
        async with gpu, resident_weights() as (target, draft):
            logging.info("Reply budget of %d tokens, effort %s", limit, chat.reasoning_effort)
            for block in generate(target, draft, ids, chat.temperature, prefix=prefix,
                                  tools=bool(tools), thinking=chat.reasoning_effort != "off",
                                  limit=limit, shared=shared, steering=steering,
                                  patch_sources=lambda: patch_sources(chat, tokenizer)):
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
                    if delta and schema is not None and "content" in delta:
                        # Commentary before a tool call isn't part of the final JSON.
                        if reply.recipient == "user":
                            content.append(delta["content"])
                    elif delta:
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
        if schema is not None and not reply.calls:
            text = "".join(content)
            if reply.finish == "stop":
                try:
                    text = checked_json(text, schema)
                except ValueError as exc:
                    raise HTTPException(502, str(exc)) from exc
            if text:
                yield {"content": text}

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
        try:
            async for delta in deltas():
                yield chunk(delta)
        except HTTPException as exc:
            error = {"message": exc.detail, "type": "invalid_model_output"}
            yield "data: " + json.dumps({"error": error}) + "\n\n"
            yield "data: [DONE]\n\n"
            return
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
    template = chat_template(source)
    uvicorn.run(app, host="127.0.0.1", port=port, proxy_headers=False)
