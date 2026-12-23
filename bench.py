"""Time the local streaming API using the model's token counts."""
import argparse
import json
import os
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter

headers = {"Content-Type": "application/json"}
parser = argparse.ArgumentParser(description=__doc__)
suite = parser.add_mutually_exclusive_group()
suite.add_argument("--math", action="store_true", help="three math and three programming prompts")
suite.add_argument("--long", action="store_true", help="one 800-token verbatim copy test")
args = parser.parse_args()
python_case = ("python", "Write a Python function for binary search on a sorted list, "
                         "with types and a docstring. Output code only.")
js_case = ("js", "Implement an LRU cache with a capacity limit using a JavaScript Map. Output code only.")
if args.math:
    cases = [
        ("warmup", "What is 7 times 8? Explain your answer."),
        ("matrix", "what's the general solution to the matrix system of equations AX = B, XC = D, "
                   "where A, B, C, D are given and X is a variable?"),
        python_case,
        ("series", "Find the sum of n / 2^n for n from 1 to infinity. Show your steps."),
        js_case,
        ("eigen", "What are the eigenvalues and eigenvectors of [[2,1],[1,2]]? Show the calculation."),
        ("merge", "Write a Python function to merge two sorted lists in linear time. Output code only."),
    ]
else:
    doc = (Path(__file__).parent / "docs/notes.md").read_text()
    end = "### Earlier speculative decoding comparison" if args.long else "| Prefix tokens"
    passage = doc[doc.index("Each target KV head"):doc.index(end)].strip()
    cases = [
        ("warmup", "What is the capital of France? Answer in one sentence."),
        python_case,
        js_case,
        ("prose", "In 100 words explain why the sky looks blue. Use plain ASCII."),
        ("copy", "Repeat the passage below verbatim. Output only the original text.\n\n" + passage),
    ]
    if args.long:
        cases = [("copy", "Repeat this entire passage word for word. Output only the original passage.\n\n" + passage)]

decoded = elapsed = 0
for name, prompt in cases:
    body = dict(messages=[dict(role="user", content=prompt)], stream=True, max_tokens=800 if args.long else 192,
                stream_options={"include_usage": True})
    conn = HTTPConnection("127.0.0.1", int(os.getenv("PORT", 8000)), timeout=180)
    tokens = None
    start = perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(resp.read())
    parts = []
    for line in resp:
        if not line.strip():
            continue
        if line == b"data: [DONE]\n":
            break
        event = json.loads(line[6:])
        if "usage" in event:
            tokens = event["usage"]["completion_tokens"]
            continue
        choice = event["choices"][0]
        if part := choice["delta"].get("content"):
            if not parts:
                first = perf_counter()
            parts.append(part)
    else:
        raise RuntimeError("Truncated stream")
    stop = perf_counter()
    conn.close()
    text = "".join(parts)
    if not text or not tokens:
        raise RuntimeError("Missing output or usage")
    if name == "copy" and not passage.startswith(text):
        raise RuntimeError("Copy differs from source")
    if name != "warmup":
        decoded += tokens - 1
        elapsed += stop - first
    print(text)
    print(f"{name}: {tokens} tokens, first text {first-start:.2f}s, total {stop-start:.2f}s, "
          f"{(tokens-1)/(stop-first):.2f} tok/s after first text, {choice['finish_reason']}", flush=True)
if args.math:
    print(f"Math and code, excluding warmup and first tokens: {decoded} tokens in {elapsed:.2f}s, "
          f"{decoded/elapsed:.2f} tok/s")
