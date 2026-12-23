"""Muse Glimmer 1.5 text decoder. One sequence, eight positions per round."""
import logging
import sys
import time
from collections import deque
from hashlib import sha256
from heapq import heappop, heappush
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx.utils import tree_unflatten

import glp
from metal import linear, pack

REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
TARGET_REV = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
DRAFT_REV = "1966a87abdb368b106ae19d1382667ecf6d0b928"
WIDTH, WINDOW, CHUNK, CONTEXT = 8, 2048, 128, 65536
# Native <|start|>assistant to header, followed by =self or =user.
ASSISTANT_TO = (200022, 140680, 328)
SELF, USER, MESSAGE = 19669, 76976, 200023
# Token for "@@", used to detect patch hunks.
PATCH_HUNK = 19821
COPY_PATHS = [list(range(i+1)) for i in range(CHUNK)]
# The app resolves all six files before starting the server.
MODEL_PATHS = {}


def model_files(draft=False):
    repo = REPO + ("-assistant" if draft else "")
    rev = DRAFT_REV if draft else TARGET_REV
    # Shard four contains only the vision tower and projector.
    files = ["model.safetensors"] if draft else [
        f"model-{i:05d}-of-00004.safetensors" for i in (1, 2, 3)]
    return [(repo, name, rev) for name in files]


def model_path(repo, name, rev):
    if "--app" in sys.argv:
        return MODEL_PATHS[name]
    return hf_hub_download(repo, name, revision=rev)


def load(draft=False):
    raw = {}
    for file in model_files(draft):
        path = model_path(*file)
        raw.update((k.removeprefix("model.language_model."), v) for k, v in mx.load(path).items())

    def matrix(*names, embed=False):
        parts = [mx.concatenate([raw.pop(f"{key}.weight_{attr}") for key in names])
                 for attr in ("packed", "scale", "offset")]
        weights = parts if embed else pack(*parts)
        mx.eval(weights)
        return weights

    weights = {}
    if draft:
        weights["fc"] = matrix("fc")
    else:
        weights["embed"] = matrix("embed_tokens", embed=True)
        weights["head"] = matrix("lm_head")
    for i in range(5 if draft else 52):
        p = f"layers.{i}."
        a, f = p + "self_attn.", p + "mlp."
        if draft:
            weights[p + "q"] = matrix(a + "q_proj")
            weights[p + "kv"] = matrix(a + "k_proj", a + "v_proj")
        else:
            weights[p + "qkvg"] = matrix(*(a + t + "_proj" for t in ("q", "k", "v", "gate")))
        weights[p + "o"] = matrix(a + "o_proj")
        weights[p + "ff"] = matrix(f + "gate_proj", f + "up_proj")
        weights[p + "down"] = matrix(f + "down_proj")
    for name, x in raw.items():
        x = x.astype(mx.float16 if draft else mx.float32)
        weights[name.removesuffix(".weight")] = x + 1 if not draft and "layernorm" in name else x
    mx.eval(weights)
    return tree_unflatten(weights)


def embed(weights, ids):
    packed, s, o = (v[ids] for v in weights["embed"])
    q = mx.stack([packed & 15, packed >> 4], axis=-1).reshape(len(ids), -1, 256)
    return ((q.astype(mx.float32) + o[..., None]) * s[..., None]).reshape(len(ids), -1)


def norm(x, w=None, eps=1e-5):
    return mx.fast.rms_norm(x, w, eps)


def heads(x):
    return x.reshape(1, len(x), -1, 128).swapaxes(1, 2)


def rope(x, pos):
    # A tree has one offset per row. MLX takes one offset per batch item.
    batch = isinstance(pos, mx.array)
    x = mx.fast.rope(x.swapaxes(0, 2) if batch else x, 128, traditional=False,
                     base=500000., scale=1., offset=pos)
    return x.swapaxes(0, 2) if batch else x


@mx.compile
def masked_attention(q, k, v, mask):
    # Group the 16 query heads sharing each KV head into one matrix multiply.
    n = k.shape[2]
    queries = (q * 128**-0.5).reshape(1, 2, -1, 128)
    scores = (queries @ k.swapaxes(-1, -2)).reshape(1, 32, WIDTH, n)
    p = mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1, precise=True)
    return (p.reshape(1, 2, -1, n) @ v).reshape(q.shape)


def attention(q, k, v, cache, layer, local=True, mask="causal"):
    # Keep the entire tentative block until the target has decided how much to commit.
    q, k, v = (t.astype(mx.float16) for t in (q, k, heads(v)))
    if layer in cache:
        k, v = (mx.concatenate(pair, axis=2) for pair in zip(cache[layer], (k, v)))
    cache[layer] = (k, v)
    # Tree masks already account for the window at each branch depth.
    m, n = q.shape[2], k.shape[2]
    if local and n > WINDOW and not isinstance(mask, mx.array):
        distance = mx.arange(n-m, n)[:, None] - mx.arange(n)
        mask = distance < WINDOW if mask is None else (distance < WINDOW) & (distance >= 0)
    if m == WIDTH and k.shape[1] == 2 and isinstance(mask, mx.array):
        y = masked_attention(q, k, v, mask)
    else:
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
    return y.swapaxes(1, 2).reshape(m, -1).astype(mx.float32)


def trim(cache, rejected, draft=False, rows=None):
    for i, pair in cache.items():
        end = pair[0].shape[2] - rejected
        start = max(0, end-WINDOW+1) if draft or i % 4 != 3 else 0
        if rows is None:
            cache[i] = tuple(t[:, :, start:end] for t in pair)
        else:
            cache[i] = tuple(mx.concatenate([t[:, :, start:-WIDTH], t[:, :, rows]], axis=2) for t in pair)


@mx.compile
def mlp(x, ff, down, draft=False):
    pair = linear(x, ff, draft=draft)
    if not draft:
        return linear(pair, down, swiglu=True)
    gate, up = mx.split(pair, 2, axis=-1)
    return linear(mx.sigmoid(gate) * gate * up, down, draft=True)


@mx.compile
def project(x, direction):
    # GLPv3 normal projection, independently for every prompt or tree row.
    h = x.astype(mx.float32)
    coeff = mx.sum(h * direction, axis=-1, keepdims=True)
    return (h - glp.STRENGTH * coeff * direction).astype(x.dtype)


def target(w, ids, cache, pos, paths=None, steering=None):
    full_mask = local_mask = "causal"
    if paths and len(paths[-1]) != len(paths):
        # Rows see their own ancestors and the committed history at their depth.
        depth = mx.array([len(p)-1 for p in paths])
        tree = mx.array([[j in p for j in range(WIDTH)] for p in paths])
        past = mx.arange(-min(pos, WINDOW-1), 0)
        full_mask = mx.pad(tree, ((0, 0), (pos, 0)), constant_values=True)
        local_mask = mx.concatenate([depth[:, None] - past < WINDOW, tree], axis=1)
        pos = pos + depth
    x = norm(embed(w, ids))
    features = []
    for i, layer in enumerate(w["layers"]):
        u = norm(x, layer["input_layernorm"])
        q, k, v, gate = mx.split(linear(u, layer["qkvg"]), [4096, 4352, 4608], axis=-1)
        q, k = norm(heads(q)) * 3.87, norm(heads(k))
        local = i % 4 != 3
        if local:
            q, k = rope(q, pos), rope(k, pos)
        y = attention(q, k, v, cache, i, local, local_mask if local else full_mask)
        # Once the last layer has its KV, only the final prompt row needs a prediction.
        if paths is None and i == 51:
            x, y, gate = x[-1:], y[-1:], gate[-1:]
        y = linear(y * mx.sigmoid(gate), layer["o"])
        x = x + norm(y, layer["post_attention_layernorm"], 1e-8)
        y = mlp(norm(x, layer["pre_feedforward_layernorm"]), layer["ff"], layer["down"])
        x = x + norm(y, layer["post_feedforward_layernorm"], 1e-8)
        if steering is not None and i in steering:
            x = project(x, steering[i])
        if i in (1, 13, 25, 37, 49):
            features.append(x)
    logits = linear(norm(x, w["norm"]), w["head"])
    return logits, mx.concatenate(features, axis=-1)


def convolve(x, kernel):
    lag = mx.concatenate([mx.zeros_like(x[:1]), x[:-1]])
    return kernel[:, 0] * x + kernel[:, 1] * lag


def conv_input(x, conv):
    dynamic = x.astype(mx.float16) @ conv["kernel_projection"].T
    kernel = mx.repeat(dynamic.reshape(len(x), 2, 2, -1), 16, axis=-1) + conv["base_kernel"]
    return convolve(x, kernel[:, 0]), kernel[:, 1]


def top16(logits):
    # Only the 16 groups with the largest maxima can contain a winner.
    groups = logits.reshape(len(logits), -1, 64)
    keep = mx.sort(mx.argsort(-groups.max(axis=-1))[:, :16])
    candidates = (keep[:, :, None] * 64 + mx.arange(64)).flatten(1)
    row = mx.arange(len(logits))[:, None]
    best = mx.argsort(-logits[row, candidates])[:, :16]
    ids = candidates[row, best]
    return ids, logits[row, ids]


def propose(w, d, anchor, features, cache, pos):
    ids = mx.array([anchor] + [201818] * (WIDTH-1))
    x = embed(w, ids)
    context = norm(linear(features, d["fc"], draft=True), d["hidden_norm"])
    for i, layer in enumerate(d["layers"]):
        u, out = conv_input(norm(x, layer["input_layernorm"]), layer["attention_conv"])
        q = linear(u, layer["q"], draft=True)
        k, v = mx.split(linear(mx.concatenate([context, u]), layer["kv"], draft=True), 2, axis=-1)
        q = rope(norm(heads(q), layer["self_attn"]["q_norm"]), pos)
        k = rope(norm(heads(k), layer["self_attn"]["k_norm"]), pos-len(context))
        y = attention(q, k, v, cache, i, mask=None)
        x = x + convolve(linear(y, layer["o"], draft=True), out)
        u, out = conv_input(norm(x, layer["post_attention_layernorm"]), layer["mlp_conv"])
        x = x + convolve(mlp(u, layer["ff"], layer["down"], draft=True), out)
    trim(cache, WIDTH, draft=True)

    h = norm(x, d["norm"])
    top, unary = top16(linear(h, w["head"], draft=True)[1:])
    selector = d["candidate_selector"]
    hidden = h[1:].astype(mx.float16) @ selector["hidden_projection"].T
    edges = hidden[:, None] * selector["successor_codebook"][top]
    prev = mx.concatenate([mx.full((1, 16), anchor), top[:-1]])
    scores = unary[:, None] + selector["predecessor_codebook"][prev] @ edges.swapaxes(1, 2)
    probs = mx.softmax(scores / 1.5, axis=-1).tolist()
    top = top.tolist()

    # Expand the most likely prefix first. The min-heap holds negative probabilities.
    queue = [(-1., [], 0, anchor)]
    tokens, paths = [], []
    for i in range(WIDTH):
        weight, parent, k, token = heappop(queue)
        tokens.append(token)
        paths.append(parent + [i])
        if i < WIDTH-1:
            for j, prob in enumerate(probs[len(parent)][k]):
                heappush(queue, (weight * prob, paths[-1], j, top[len(parent)][j]))
    return tokens, paths


def sample(logits, temperature):
    if not temperature:
        return mx.argmax(logits, axis=-1)
    return mx.random.categorical(20 * mx.tanh(logits * (0.19611613513818404 / 20)) / temperature)


def accept(ids, paths, picks, recent, tools=False):
    path, block = [], []
    token = ids[0]
    for i, branch in enumerate(paths):
        if branch[:-1] == path and ids[i] == token:
            path = branch
            recent.append(token)
            token = picks[i]
            # Without tools, only allow reasoning and a direct answer.
            if not tools and tuple(recent) == ASSISTANT_TO and token != SELF:
                token = USER
            block.append(token)
            if token in (200001, 200008):
                break
    return path, block


def system_cache(file, tokens, snapshot=None, *, profile=""):
    """One private, replaceable checkpoint. Only the system prefix goes to disk."""
    if file is None or len(tokens) < 1024:
        return
    key = sha256(f"{TARGET_REV}:{DRAFT_REV}:{profile}{tokens}".encode()).hexdigest()
    try:
        if snapshot is None:
            if not file.is_file():
                return
            data, meta = mx.load(file, return_metadata=True)
            if meta.get("prefix") == key:
                kv = {i: (data[f"k{i}"], data[f"v{i}"]) for i in range(52)}
                mx.eval(kv, data["hidden"])
                logging.info("Restored %d system tokens from disk", len(tokens))
                return tokens, kv, [data["hidden"]], {}
        else:
            _, kv, states, _ = snapshot
            data = {f"{name}{i}": t for i, pair in kv.items() for name, t in zip("kv", pair)}
            data["hidden"] = mx.concatenate(states)[1-WINDOW:]
            file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=file.parent) as tmp:
                path = Path(tmp) / file.name
                mx.save_safetensors(path, data, {"prefix": key})
                path.chmod(0o600)
                path.replace(file)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        logging.warning("Skipping system cache: %s", exc)


def cached_prefix(prompt, saved, system):
    best = 0, {}, [], {}
    candidates = [system, *(item for entry in saved for item in entry)]
    for tokens, kv, states, draft in filter(None, candidates):
        if best[0] < len(tokens) < len(prompt) and prompt[:len(tokens)] == tokens:
            best = len(tokens), kv.copy(), states, draft.copy()
    return best


def generate(w, d, prompt, temperature=0, prefix=None, tools=False, thinking=True, limit=CONTEXT,
             shared=0, patch_sources=None, steering=None):
    cache, draft_cache = {}, {}
    pos, features = 0, []
    system = min(shared, 8192) // CHUNK * CHUNK
    if prefix is not None:
        # A change of residuals invalidates both KV and DFlash features.
        profile = glp.PROFILE if steering is not None else ""
        if prefix.get("profile", "") != profile:
            prefix.pop("entries", None)
            prefix.pop("system", None)
            prefix["profile"] = profile
        # A background title request can arrive between turns of the same chat.
        saved = prefix.setdefault("entries", deque(maxlen=2))
        if system and (not prefix.get("system") or prefix["system"][0] != prompt[:system]):
            prefix["system"] = system_cache(prefix.get("file"), prompt[:system], profile=profile)
        pos, cache, features, draft_cache = cached_prefix(prompt, saved, prefix.get("system"))
        # Drop stale snapshots before extending a large cache.
        if len(prompt) + limit > CONTEXT // 2:
            saved.clear()
        prefix["reused"] = pos
        current = [None, None]
    reused, started = pos, time.perf_counter()
    logging.info("Reading prompt (%d tokens, %d reused)", len(prompt), reused)
    for start in range(pos, len(prompt), CHUNK):
        last = start + CHUNK >= len(prompt)
        if prefix is not None and last and start:
            current[0] = prompt[:start], cache.copy(), features, draft_cache.copy()
        ids = mx.array(prompt[start:start+CHUNK])
        logits, hidden = target(w, ids, cache, pos, steering=steering)
        trim(cache, 0)
        pos += len(ids)
        hidden = hidden.astype(mx.float16)  # The draft projection takes FP16 inputs.
        features = features[-(WINDOW // CHUNK):] + [hidden]
        mx.eval(hidden, cache, logits if last else None)
        if prefix is not None and pos == system and not draft_cache:
            prefix["system"] = prompt[:pos], cache.copy(), features, {}
            system_cache(prefix.get("file"), prompt[:pos], prefix["system"], profile=profile)
        if prefix is not None and not last:
            if "--app" in sys.argv or (pos - reused) % 512 == 0:
                logging.info("Prompt %d/%d tokens at %.1f tok/s", pos, len(prompt),
                             (pos - reused) / (time.perf_counter() - started))
            yield []  # Let the server observe a disconnect between chunks.
    if prefix is not None:
        saved.appendleft(current)
        committed = prompt.copy()
    features = mx.concatenate(features)[1-WINDOW:]
    recent = deque(prompt[-2:], maxlen=3)
    anchor = sample(logits, temperature).item()
    elapsed = time.perf_counter() - started
    logging.info("Prompt processed in %.2fs at %.1f tok/s", elapsed, (pos - reused) / elapsed)
    yield [anchor]
    # Start with one 32-row tile. Only widen after a fully verified match.
    stops = range(WIDTH, len(prompt)-WIDTH+2)
    lookup = {tuple(prompt[i-WIDTH:i]): (prompt, i) for i in stops} if not temperature else {}
    patches = {}
    tail = deque([anchor], maxlen=WIDTH)
    block = [anchor]
    width = 32
    while True:
        # Index patch sources lazily, only once a patch hunk appears.
        if patch_sources is not None and not temperature and PATCH_HUNK in block:
            for source in patch_sources():
                for i in range(WIDTH, len(source)-WIDTH+2):
                    patches.setdefault(tuple(source[i-WIDTH:i]), (source, i))
            patch_sources = None
        match = patches.get(tuple(tail)) or lookup.get(tuple(tail))
        if match:
            ids = [anchor]
        else:
            ids, paths = propose(w, d, anchor, features, draft_cache, pos)
            features = None
            if len(paths[-1]) == WIDTH:
                match = patches.get(tuple(ids)) or lookup.get(tuple(ids))
        if match:
            source, offset = match
            # Diff context runs are usually short.
            cap, tile = (width, 32) if source is prompt else (16, WIDTH)
            available = min(len(source)-offset+len(ids), limit+len(prompt)-pos, cap)
            size = max(WIDTH, available//tile*tile)
            ids += source[offset:offset+size-len(ids)]
            paths = COPY_PATHS[:size]
        logits, hidden = target(w, mx.array(ids), cache, pos, paths=paths, steering=steering)
        if tools and not thinking and ASSISTANT_TO[-1] in ids:
            # Mask only the self recipient, never the same token in code or prose.
            for i, path in enumerate(paths):
                if tuple((list(recent) + [ids[j] for j in path])[-3:]) == ASSISTANT_TO:
                    logits[i, SELF] = -mx.inf
        picks = sample(logits, temperature)
        mx.eval(picks, hidden, cache, draft_cache)
        path, block = accept(ids, paths, picks.tolist(), recent, tools)
        width = CHUNK if len(path) == len(ids) >= 32 else 32
        # A straight prefix needs only a slice. Gather noncontiguous rows otherwise.
        rows = None if path[-1] == len(path)-1 else mx.array(path) - WIDTH
        trim(cache, len(ids)-len(path), rows=rows)
        pos += len(path)
        accepted = hidden[:len(path)] if rows is None else hidden[mx.array(path)]
        # The drafter needs every committed feature since its last pass.
        features = accepted if features is None else mx.concatenate([features, accepted])[1-WINDOW:]
        if prefix is not None and pos <= len(prompt) + limit:
            # Only inputs on the verified path have KV. The last prediction is still pending.
            committed.extend(ids[i] for i in path)
            current[1] = committed, cache.copy(), [features], draft_cache.copy()
            # Repeated prompts and continuations share the same full-attention history.
            if start > CONTEXT // 2:
                for i in range(3, len(cache), 4):
                    current[0][1][i] = tuple(t[:, :, :start] for t in cache[i])
        anchor = block[-1]
        tail.extend(block)
        yield block
