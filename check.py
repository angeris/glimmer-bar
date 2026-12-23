"""Check text routing, projections, draft selection and masked attention."""
import json
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
from chat import Function, tool_call
from glimmer import (ASSISTANT_TO, CONTEXT, COPY_PATHS, MESSAGE, SELF, USER,
                     WIDTH, WINDOW, accept, masked_attention, system_cache, top16)
from metal import linear, pack

# A header can span blocks. Keep a private thought, then redirect a tool
# recipient to the user branch without accepting any of the tool's KV rows.
start, assistant, to = ASSISTANT_TO
recent = deque([start, assistant], maxlen=3)
straight = [[0], [0, 1]]
assert accept([to, SELF], straight, [SELF, MESSAGE], recent)[1] == [SELF, MESSAGE]
assert accept([start, assistant], straight, [assistant, to], recent)[1] == [assistant, to]
path, block = accept([to, 41, USER], [*straight, [0, 2]], [41, 99, MESSAGE], recent)
assert path == [0, 2] and block == [USER, MESSAGE]
recent = deque([start, assistant], maxlen=3)
assert accept([to, 41, USER], [*straight, [0, 2]], [41, 99, MESSAGE], recent, tools=True)[0] == [0, 1]
print("text routing PASS")

# A long prompt match still has to stop at the first target correction.
for size in (16, 32, 64, 96, 128):
    ids = list(range(size))
    for split in (1, 7, size//2, size - 1, size):
        picks = list(range(1, size+1))
        picks[split-1] = 900
        path, block = accept(ids, COPY_PATHS[:size], picks, deque(maxlen=3))
        assert path == ids[:split] and block == picks[:split]
print("wide verification PASS")

# A tool header may be shared only through its exact token prefix.
with TemporaryDirectory() as folder:
    file = Path(folder) / "system.safetensors"
    ids = list(range(1024))
    kv = {i: (mx.array([i]), mx.array([-i])) for i in range(52)}
    states = [mx.arange(1024)[:, None]]
    system_cache(file, ids, (ids, kv, states, {}))
    assert file.stat().st_mode & 0o077 == 0
    assert system_cache(file, ids[:-1] + [0]) is None
    _, restored, hidden, draft = system_cache(file, ids)
    assert not draft and mx.array_equal(hidden[0], states[0]).item()
    assert all(k.item() == i and v.item() == -i for i, (k, v) in restored.items())
print("system cache PASS")

schema = {"properties": {"terms": {"type": "array"}, "label": {"type": "string"}}, "required": ["terms"]}
tools = {"lookup": Function(name="lookup", parameters=schema)}
body = ('<atem:function_calls><atem:invoke name="lookup">'
        '<atem:parameter name="terms">["a&b", "c"]</atem:parameter>'
        '<atem:parameter name="label"> 007 </atem:parameter></atem:invoke></atem:function_calls>')
call = tool_call(body, "lookup", tools)
assert json.loads(call["function"]["arguments"]) == {"terms": ["a&b", "c"], "label": " 007 "}
for bad in (body[:-1], body.replace("lookup", "unknown"), body.replace('["a&b", "c"]', "42")):
    try:
        tool_call(bad, "lookup", tools)
    except ValueError:
        continue
    raise AssertionError("accepted invalid tool call")
print("tool calls PASS")

rng = np.random.default_rng(42)
# Cover repeated 8-row tiles, unsplit 24-row tiles and padded 8/16/24-row tails.
for m, k in [(1, 256), (8, 6656), (8, 19968), (13, 19968), (17, 4096), (29, 6656),
             (33, 6656), (72, 4096), (77, 6656), (85, 19968), (101, 19968), (120, 6656), (128, 19968)]:
    q = rng.integers(16, size=(128, k), dtype=np.uint8)
    s = rng.uniform(0.0001, 0.01, (128, k // 256)).astype(np.float16)
    o = rng.uniform(-12, -4, s.shape).astype(np.float16)
    packed = pack(mx.array(q[:, ::2] | q[:, 1::2] << 4), mx.array(s), mx.array(o))
    w = (q.astype(float) + o.repeat(256, axis=1)) * s.repeat(256, axis=1)
    x = rng.standard_normal((m, k), dtype=np.float32)
    x[-1, 0] = 3.2
    if m > 1:
        x[0] = 0
        x[1, :5] = [127, 0.5, 1.5, -0.5, -1.5]
    scale = np.maximum(abs(x).max(1, keepdims=True)/127, 2**-24).astype(np.float16).astype(np.float32)
    for draft in (False, True):
        a = x.astype(np.float16) if draft else np.rint(x/scale).clip(-127, 127) * scale
        got = np.asarray(linear(mx.array(x), packed, draft=draft))
        np.testing.assert_allclose(got, a @ w.T, atol=3e-4, rtol=3e-5)
        if not draft and m > 32:
            # Tile choices and padding must preserve the per-token arithmetic.
            blocks = [linear(mx.array(x[i:i+8]), packed) for i in range(0, m, 8)]
            np.testing.assert_array_equal(got, np.asarray(mx.concatenate(blocks)))
    if k == 19968:
        gate, up = mx.array(x), mx.array(x[:, ::-1].copy())
        ref = linear(mx.sigmoid(gate) * gate * up, packed)
        fused = linear(mx.concatenate([gate, up], axis=1), packed, swiglu=True)
        assert mx.array_equal(fused, ref).item()
    print(m, k, "PASS")

scores = rng.standard_normal((7, 202048), dtype=np.float32)
scores[0] = 0
scores[1, :16] = 20
scores[2] = np.rint(scores[2])
ids, values = top16(mx.array(scores))
expected = np.argsort(-scores, axis=1, kind="stable")[:, :16]
np.testing.assert_array_equal(np.asarray(ids), expected)
np.testing.assert_array_equal(np.asarray(values), np.take_along_axis(scores, expected, axis=1))
print("top16 PASS")

mx.random.seed(42)
q = mx.random.normal((1, 32, WIDTH, 128), dtype=mx.float16) * 3.87
tree = mx.eye(WIDTH, dtype=mx.bool_) | (mx.arange(WIDTH) == 0)
for past in (96, WINDOW-1, 4096, 8192-WIDTH, 32768-WIDTH, CONTEXT-WIDTH):
    k, v = mx.random.normal((2, 1, 2, past+WIDTH, 128), dtype=mx.float16)
    history = mx.ones((WIDTH, past), dtype=mx.bool_)
    if past == WINDOW-1:
        history = (mx.arange(WIDTH)[:, None] == 0) | (mx.arange(past) > 0)
    mask = mx.concatenate([history, tree], axis=1)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
    np.testing.assert_array_equal(np.asarray(masked_attention(q, k, v, mask)), np.asarray(ref))
print("masked attention PASS")
