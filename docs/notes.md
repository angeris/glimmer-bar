# glimmer-bar 0.2.1 build notes and benchmarks

Run Muse Glimmer 1.5 on Apple silicon from the macOS menu bar. The app serves an OpenAI-compatible chat API on `http://127.0.0.1:8000/v1` with streaming, tool calls and multi-turn prompt caching. The model ID is `glimmer-1.5`.

## Build and run

Use an Apple silicon Mac running macOS 27 or later with the Xcode command-line tools and [uv](https://github.com/astral-sh/uv). Allow about 16.1 GB of disk space for the model and assistant. The benchmarks below used an M2 with 24 GB of unified memory.

```sh
git clone https://github.com/angeris/glimmer-bar.git
cd glimmer-bar
mac/build.sh
open build/glimmer-bar.app
```

The build produces `build/glimmer-bar.app` and `build/glimmer-bar-0.2.1.zip`. The app is signed locally and bundles Python, MLX and the server. Run `mac/build.sh --dmg` to also create a drag-to-Applications installer with dmgbuild. Model weights, logs and caches stay outside the app. For regular use, move the app to `~/Applications` before enabling **Launch at Login**.

## Mac app

Click the sparkles icon in the menu bar. glimmer-bar runs without a main window or Dock icon.

The app uses the shared Hugging Face cache by default. Click **Choose Folder…** in the download prompt or open the sparkles menu and select **Model Folder → Choose Folder…**. Pick an existing Glimmer folder or create an empty one. The app remembers your choice across launches and restarts the server if it was running. To switch back, select **Model Folder → Hugging Face Cache**.

Glimmer can use a Hugging Face cache, its Glimmer model snapshot, or a folder containing the first three INT4 shards, the assistant's `model.safetensors`, `tokenizer.json` and `chat_template.jinja` together. It leaves the original files in place and asks before downloading any missing files to the selected location. The full set takes about 16.1 GB. Choose **Cancel** to stay stopped or **Start Server** to try again. Once the files are present, serving works offline.

**Cache** shows how many prompt tokens came from a previous request or a saved checkpoint and how many are new. During longer prompts the menu estimates the remaining time to read them. **Prompt** measures newly processed tokens per second. **Generation** measures output after the first token, including reasoning. Click a reading to copy it.

**Unload When Idle** defaults to 15 minutes. Choose 1, 5, 15, 30 or 60 minutes, or **Never**. The app and terminal server share this setting in `~/Library/Application Support/Glimmer/idle.json`. Changes take effect within five seconds while idle. After the last chat finishes or is cancelled, the timer starts. When it expires the server releases both models and in-memory conversation caches. The API stays available and the next chat reloads the weights. Health checks and model discovery leave the timer alone.

Hold **Option** when opening the menu to reveal **Measure GPU Energy** in place of **View Log**. Enable it before a chat, then run a longer generation such as `uv run bench.py --long`. The **GPU** row shows estimated average watts and tokens per joule after the first token. It needs at least one second of generation. The estimate includes other apps using the GPU and excludes CPU, display and other battery use. The experimental meter uses the macOS IOReport GPU energy counter and shows **Unavailable** if the Mac doesn't expose it. Hold Option again to turn it off.

Choose **Token Limits…** to change the maximum output (default 16,384 tokens) and the total budget (default and maximum 65,536). The app and terminal server read `~/Library/Application Support/Glimmer/limits.json` on each request. Saving changes keeps the model and KV cache warm.

**Copy Base URL** and **Copy Model ID** show their values and copy them with one click. You can also change the appearance or view the log. **Stop Server** releases model memory. **Quit glimmer-bar** stops the server and exits the app.

**Launch at Login** is optional and off by default. Enable it in the sparkles menu to start the server when you sign in. If macOS requires approval, the menu points you to System Settings. You can switch it off from the same menu.

The app listens only on `127.0.0.1:8000`. The current session log lives in `~/Library/Logs/Glimmer/server.log`, and the app's system checkpoint lives in `~/Library/Caches/Glimmer/system.safetensors`.

### GLP Steering

**GLP Steering** is available in [v0.2.1](https://github.com/angeris/glimmer-bar/releases/tag/v0.2.1) and starts off. This experimental vector is designed to reduce refusals and may change other answers too.

1. Click **GLP Steering → Open Hugging Face**. Sign in and review the [Responsible Use Agreement](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP). Accept it there if you agree.
2. Click **GLP Steering** again. Choose **Download & Enable** if your local Hugging Face account has access. If you signed in through a browser, you can download `muse-glimmer-15-ref-last-L4-51-a09-v3.gguf` from **Files and versions** and use **Choose GGUF…** instead.
3. Click the same menu item to turn it off or back on. A checkmark means it’s on. Each new request from any client uses the current setting, including requests to the terminal server. An active reply finishes in its original mode.

The app checks the 1.3 MB file against a pinned SHA-256 digest and stores a private copy in `~/Library/Application Support/Glimmer/`. The vector is separate from the model and is never bundled. After setup the switch works offline. The weights stay loaded when you switch. Memory and disk checkpoints from one mode cannot be reused in the other.

The [Weightless experiment](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/) used NVFP4 on an RTX 5090. This port applies the [GLPv3 projection](https://weightle.ss/spec/) to the INT4 target on Apple silicon. At each layer from 4 through 51, it subtracts 90% of the residual’s component along that layer’s unit vector after the feed-forward block. The draft model receives the resulting target features. Its own layers are unchanged. Results can differ across quantizations and hardware.

See the [M2 comparison with GLP off and on](patch-bench.md#does-glp-change-the-result) for paired editing prompts and timings on fixed inputs.

## Terminal

Quit the app before running `uv run serve.py` on the same port. Set `PORT` to change the command-line server's port.

In the foreground the terminal shows model loading, token counts, prompt progress every 512 tokens, prompt time and generation speed. These messages omit prompt text and replies.

The first chat request loads 16.1 GB of weights from the shared Hugging Face cache, downloading them if needed. Model discovery only needs the server. It uses Meta’s [native INT4 text weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant). Both revisions are pinned in `glimmer.py`. Subsequent runs work offline with `HF_HUB_OFFLINE=1 uv run --offline serve.py`.

## Chat

Glimmer-bar allows up to **65,536 tokens** for the prompt and reply combined. [Meta lists a native context of 1M+ tokens](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4). Both pinned configs specify 1,048,576 positions. The 13 full-attention layers use 13 KiB per token for FP16 keys and values. That’s 832 MiB at 64K or 13 GiB at the native limit, before weights, local attention, additional cached requests and temporary buffers.

Use `http://127.0.0.1:8000/v1` and model `glimmer-1.5`. The server requires no API key. If a client insists on one, use `local`. Any process on this Mac can call the API.

Both `GET /models` and `GET /v1/models` list Glimmer, its active context limit, supported response formats, tool support and reasoning settings. Append `/glimmer-1.5` to either path for the individual record. Chat works at `/chat/completions` and `/v1/chat/completions`. For DeepSeek Harness (dsh), choose `openai-completions` and use the base URL above. Its chat client requires a placeholder such as `Authorization: Bearer local`. Glimmer ignores that header.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-1.5","messages":[{"role":"user","content":"Write a Python binary search."}],"stream":true}'
```

The server handles text and function calls, one request at a time. It accepts strings and arrays of text parts. It uses greedy decoding by default and accepts `temperature`, `stream` and `max_tokens` (also `max_completion_tokens`). The reply is capped by the smallest of the client request, the configured output limit and the space left after the prompt and tools. If no room remains, the server returns HTTP 400. Model discovery reports both limits as `max_output_tokens` and `context_length`. Clients such as dsh may have their own saved limits.

`reasoning_effort` defaults to `off` for direct answers. The levels `low`, `medium`, `high` and `xhigh` use Glimmer's bundled template. They influence reasoning length without fixing a token count. Reasoning counts toward the reply budget. With thinking enabled the server streams Glimmer's trace in `delta.reasoning_content` and its visible text in `delta.content`. The non-streaming response uses the same fields on `message`. dsh can store both in its conversation history. The terminal logs counts only. Request `stream_options.include_usage` to get counts with streaming.

Send OpenAI function definitions in `tools`. Glimmer uses its bundled template to read those definitions. The server sends each complete call as an indexed `delta.tool_calls` entry with a name, ID and JSON arguments. The turn ends with `finish_reason` set to `tool_calls`. dsh handles execution and permissions. Return the assistant message followed by a `tool` message with the matching `tool_call_id`. The server itself makes no tool requests. Use `tool_choice: "none"` to disable new calls.

The tested dsh versions discover the model and context size from `/v1/models`. They read the effort choices from the saved model's `reasoningEfforts` mapping. The desktop profile used in the benchmarks maps `off` to `null` and each other level to its own name.

During generation, MLX asks macOS to keep the model weights resident. It releases the reservation between requests. macOS can then page out weights, so the next response may take longer to start. The 16.1 GB download represents about 15.0 GiB of weights. On this 24 GiB Mac, the server footprint after a long tool conversation was 16.3 GiB with a 17.5 GiB peak. Longer contexts can use more.

The server keeps up to two requests in memory so a short background title request can fit alongside a chat. Above a 32K token budget it reuses the best prefix and releases older entries before extending the cache. Each can reuse the prompt up to its final chunk, or the prompt plus the verified part of the reply. The server picks the longest exact token match with at least one new token to read. Edits, omitted reasoning and changes to how tool calls are formatted can shorten the match. See `usage.prompt_tokens_details.cached_tokens` for the actual count.

With tools enabled, Glimmer places its current date and reasoning instruction after the system instructions and tool definitions. All five efforts can reuse the same checkpoint across days. Dates or other changing text supplied by a client can still shorten the match. Changing from the earlier date layout requires one fresh prefill.

The server saves one local checkpoint when the stable prefix spans at least 1,024 tokens. The terminal version uses `.run/system.safetensors`. It stores up to 8,192 tokens of KV and draft features in 128-token increments, about 327 MB at most. This file contains model state derived from system instructions and tool definitions. Treat it as private. Response schemas, conversation turns and replies stay in RAM. After a restart or idle unload the server restores the file only on a matching prefix and model revision. To clear both caches, stop the server and delete the file.

Stopping a request in dsh disconnects the stream. Glimmer checks between 128-token prefill chunks. The current GPU work can finish before the next request starts.

### Structured output

Set `response_format` to `{"type":"json_object"}` for a JSON object, or supply a JSON Schema for a particular shape. Omit the option or use `{"type":"text"}` for ordinary text.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glimmer-1.5",
    "messages": [{"role":"user","content":"What is 6 times 7? Give the integer answer."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "result",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {"answer":{"type":"integer"}},
          "required": ["answer"],
          "additionalProperties": false
        }
      }
    }
  }'
```

Glimmer receives the schema through its native template. The server validates completed JSON locally against Draft 2020-12 before delivering it as a string in `message.content`. This validation applies with either value of `strict`. Decoding itself is unconstrained. Use local schema references. The validator never fetches external schemas.

Streaming sends reasoning and tool calls as usual and holds the final JSON for validation, then sends it in one content delta. An invalid completed answer produces HTTP 502 or an `error` event followed by `[DONE]` on an open stream. A token limit can leave partial JSON. Check for `finish_reason: "length"` before parsing.

## Checks and timings

- `uv run check.py` checks text routing, rejection of incorrect guesses in wide batches, checkpoint permissions and prefix matching, tool arguments, Metal projections against NumPy, draft selection against a full vocabulary sort, and masked attention against MLX through 65,536 positions.
- `uv run check_api.py` checks overnight prefix reuse, structured output, streaming and idle unloading. It uses the pinned tokenizer and chat template from the local Hugging Face cache and substitutes tiny arrays for model weights.
- `uv run bench.py` times a warm-up and four requests to the running server. Time to first text includes prompt processing. Decode speed uses the reported token count after the first token. Use `uv run bench.py --long` for just the 800-token copy test.
- `uv run bench.py --math` warms up on arithmetic, then alternates three math questions with three programming tasks. Each reply has a 192-token cap. The pooled rate divides all tokens after each first token by the sum of their decode times, excluding warm-up.
- Run the standalone kernel benchmark from this directory with the shared `verify.metal` file present.

```sh
xcrun clang++ -std=c++17 -O3 -fobjc-arc -framework Foundation -framework Metal glimmer_m2.mm -o /tmp/glimmer_m2
/tmp/glimmer_m2
```

### Automatic patch speculation

Read [Glimmer, can you fix yourself?](patch-bench.md) for the original patches, reasoning excerpts, multi-turn reviews and Metal benchmarks.

During greedy decoding, the first generated @@ triggers indexing of at most 16,384 characters of recent multiline user and tool messages. The system adds diff line prefixes for space, minus, and plus. If eight tokens match, it tries up to 16 positions and the target checks each guess. No client changes or disk reads for sources are needed.

A paired warm M2 Air benchmark loaded both Glimmer and DFlash. Glimmer wrote its own changes across nine real requests to write patches in apply_patch format, one pair per prompt, including two rejected test drafts. Interleaved old and new decoder rounds measured time after the first token. Baseline reached 21.15 tok/s in 101.57 s. Automatic speculation reached 25.15 tok/s in 84.53 s. Throughput rose 18.9%. Including shared measured prompt time of 68.17 s, estimated time fell 10.0%. Three replies matched token for token and six differed, including code, context or formatting. Different batch shapes can affect rounding, but no proven cause was established. Model loading is excluded.

A controlled replay used identical fixed outputs of 2,149 tokens per decoder and forced the recorded token only after target evaluation. Throughput rose 20.6% from 21.26 to 25.64 tok/s. Results vary by edit.

### Math and programming on the 24 GB M2

The target quantizer now writes contiguous 8×8 activation blocks for eight-row decode and 32-row prompt tiles. Each block fits in 128 bytes. During decode each SIMD lane reads a pair of FP16 values. The shader unrolls two iterations of the weight loop. The packed weights, quantization arithmetic and speculative tree are unchanged.

I ran the six `bench.py --math` prompts directly through both decoders twice with greedy decoding. The two versions shared weights and built independent caches. They alternated which ran first each round. The second pass reversed the prompt order and the starting decoder for each prompt. Both versions matched all 1,948 output token IDs and all 330 round boundaries across the two passes. Rates pool elapsed time after each first token and exclude the warm-up, model loading and HTTP.

| Prompt | Tokens per pass | Rounds per pass | Before, tok/s | After, tok/s |
| --- | ---: | ---: | ---: | ---: |
| AX = B, XC = D | 192 | 46 | 14.80 | 15.09 |
| Python binary search | 155 | 24 | 25.43 | 25.30 |
| Infinite series | 192 | 31 | 24.91 | 25.16 |
| JavaScript LRU cache | 149 | 22 | 26.22 | 26.19 |
| Eigenvalues and eigenvectors | 192 | 28 | 21.47 | 21.68 |
| Python merge | 94 | 14 | 19.75 | 19.54 |
| **All six** | **974** | **165** | **21.10** | **21.25** |

The new decoder won 215 of 330 paired rounds, with a median saving of 2.44 ms. Pooled throughput rose 0.7% overall and 2.0% on the matrix question. Code alone fell 0.5%. Absolute speeds varied considerably between passes, so small differences are uncertain. The three math answers reached the token cap.

A separate `bench.py --math` run against the updated local server streamed 26.40 tok/s overall. The matrix prompt took 0.88 s to first text and streamed at 18.87 tok/s. All six responses matched the direct decoder text. Use the paired table above to estimate the effect of the change.

Draft acceptance explains much of the speed difference between prompts. The matrix question emitted 4.15 tokens per round after the first token, compared with 6.42 for binary search. Excluding the final round, the target accepted 46% and 81% of the seven proposed tokens respectively.

### Prompt tiles on the same M2

Previously a padded 104-row batch ran as thirteen eight-row tiles. Now the target projects 96 rows in three 32-row tiles and handles the last eight separately. The split applies when the batch has at least two full 32-row tiles and would otherwise use eight or 16 rows per tile. For shorter batches the extra dispatch and concatenation offset the savings in layer tests.

I timed the full target on single prompt chunks made from the benchmark output tokens, starting with empty caches. Each row reports median elapsed time across three paired runs with alternating order. All 12 comparisons matched the final logits, draft features and every layer's keys and values exactly.

| Input tokens | Padded rows | Before | After | Time saved |
| ---: | ---: | ---: | ---: | ---: |
| 77 | 80 | 1.665 s | 1.582 s | 5.0% |
| 85 | 88 | 1.870 s | 1.719 s | 8.1% |
| 101 | 104 | 2.250 s | 2.007 s | 10.8% |
| 128 | 128 | 2.378 s | 2.292 s | 3.6% |

These are short tests on selected lengths. The 128-row case uses the new activation layout without splitting. Long prompts consist mostly of 128-row chunks.

### Earlier dsh benchmark with tools and thinking

I used the desktop profile and streaming adapter with all 33 tool definitions at `medium` effort. The adapter received a reasoning block, text, then a `web_search` call with an array of queries. A mock result let the test verify the follow-up answer without making an external search. A separate test with thinking off completed a call and used its result without streaming reasoning.

| Request | Prompt tokens | Reused | Prompt time | First streamed text or reasoning |
| --- | ---: | ---: | ---: | ---: |
| First chat | 9,281 | 0 | 189.35 s | 190.54 s |
| Return tool result | 9,432 | 9,216 | 4.55 s | 5.99 s |
| New chat with the same system message and tools | 8,379 | 8,320 | 1.42 s | 2.48 s |

### Streaming speed on this 24 GB M2

[Apple rates the M2 at 100 GB/s](https://support.apple.com/en-us/111867). Using decimal GB, a warm eight-position round reads about 12.981 GB of target layers, 1.544 GB of draft layers and two passes over the 0.693 GB output head. The embedding and selector tables use indexed lookups. The full tables do not cross memory every round.

For an average of `a` committed tokens per round, the ideal rate is `100 × a / 15.911` tok/s. Perfect acceptance gives **50.3 tok/s**. At 6.4 tokens per round the bound falls to 40.2 tok/s. At 2.8 it falls to 17.6 tok/s. A single-token target pass alone tops out at about 7.3 tok/s. The estimates assume one read of each weight per pass and ignore compute, KV traffic, synchronization and contention. A synthetic read on this machine peaked at 83.6 GB/s including the output writes.

For greedy decoding, eight consecutive tokens matching the prompt can supply a longer draft. The match can come from the output so far or a straight eight-token proposal. Glimmer starts by checking 32 positions. Once it verifies the entire match, it can check up to 128 positions at a time in 32-row tiles. The target still checks every token. At the first mismatch it keeps the correction, discards the remaining guesses and returns to shorter batches.

A 32-position tile reads about 13.67 GB of target weights. That gives a bandwidth-only estimate of 234 tok/s if all guesses match and the drafter is skipped. The wider path also has to perform four times the target arithmetic per tile. Its measured peak of 50.81 tok/s comes from doing more work per weight read than the original eight-position path.

| Warm stream | Original, tok/s | Fixed 32, tok/s | Adaptive, tok/s | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| Python binary search | 23.03 | 24.84 | 25.22 | 155 |
| JavaScript LRU cache | 24.80 | 26.13 | 28.63 | 149 |
| Sky explanation | 11.09 | 12.12 | 12.43 | 67 |
| Verbatim passage | 30.44 | 42.64 | 48.64 | 192 |

Outputs matched across versions. The copy test stopped at 192 of the source's 254 tokens. The adaptive figure is the median of 46.48, 48.64 and 50.38 tok/s. Other cells are single runs. Only copying used the wider path in these tests. Treat variation on the other prompts cautiously.

For a longer passage, the adaptive decoder streamed 512 tokens at 50.05 and 50.07 tok/s, then 800 at **50.81 tok/s**. All three outputs exactly matched the source prefixes. Prompt processing is excluded. The 800-token run reused 1,024 of the 1,121 input tokens and returned the first text in 2.05 s. The tradeoff is burstier output. A full 128-position check took about 2.4–2.6 s between bursts. Ordinary decoding still uses eight positions. Earlier 512-token runs with fixed 32-position batches reached 30.5 and 40.8 tok/s, including a 4.6-second stall during swap activity on the slower run.

### Fresh prefill on the 10-core M2 GPU

For a full 128-token chunk before the last one, all 52 layers compute the query, key, value and gate projection. The first 51 also compute the attention output and feed-forward projections. Counting two operations per multiply-add gives 49.48 billion operations per token for the projections alone. At 100 tok/s that would require 4.95 TFLOPS. An isolated Metal test reusing half-precision inputs in registers with float accumulation achieved 3.08 TFLOPS at the median and 3.45 at best across 15 runs. Other kernels and hardware can produce different results.

I compared 128-row projections using the first layer’s real weights in randomized order. Times are medians of 13 runs in milliseconds. The original custom kernel includes activation quantization. Both MLX alternatives received the rounded activations in FP16 ahead of time. MLX INT4 uses two 128-element groups per native 256-element group with repeated scales and biases. The dense test unpacks the weights ahead of time. Both MLX alternatives round the outputs differently.

| Projection | Original Metal | MLX INT4 | Dense FP16 |
| --- | ---: | ---: | ---: |
| Gate and up | 25.97 | 27.91 | 23.94 |
| Down | 14.44 | 15.63 | 14.17 |
| Query, key, value and gate | 5.59 | 5.80 | 5.05 |
| Attention output | 2.84 | 2.88 | 2.59 |

The server keeps one set of INT4 weights. In this earlier experiment the target quantizer wrote 8×32 blocks for full 32-row tiles. For the down projection it also computed SwiGLU during quantization. The standalone activation and quantization step fell from 0.68 to 0.46 ms per 128 rows in the prototype.

I alternated the original and updated decoders on the same fresh prompt with warm weights and separate KV caches. These are cumulative times for a single run.

| Prompt tokens | Before | After | Before, tok/s | After, tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 19.83 s | 19.71 s | 51.65 | 51.95 |
| 2,048 | 40.02 s | 39.70 s | 51.17 | 51.59 |
| 4,096 | 81.32 s | 80.60 s | 50.37 | 50.82 |
| 4,216 | 83.85 s | 83.76 s | 50.28 | 50.34 |

The updated path won 26 of 32 full chunks. The last 120 tokens took 3.15 s versus 2.53 s originally. In a separate warm test of one layer's four projections at 120 rows, median time fell from 46.26 to 45.69 ms across 25 trials. The full run matched every layer's KV, the draft inputs, final logits and 32 generated tokens. The overall speed difference was small.

### Prefill and reply reuse on this 24 GB M2

These local HTTP measurements time the first text or reasoning chunk with the weights already loaded. A separate title request ran between the Python answer and its follow-up. The effort tests used the same system message and weather tool, and requested six output tokens.

| Request | Tokens reused after / total | Before | After |
| --- | ---: | ---: | ---: |
| Follow-up after 155 tokens of Python | 188 / 209 | 4.16 s | 0.52 s |
| High to medium | 1,408 / 1,584 | 31.49 s | 4.11 s |
| Medium to off | 1,408 / 1,597 | 31.42 s | 4.41 s |

The original decoder reused zero tokens on these three requests. The Python answer and follow-up matched exactly. With the local and installed dsh adapters, aborting during a 2,176-token prompt stopped prefill before decoding. An immediate follow-up finished 2.79 s and 2.59 s after cancellation respectively.

With all 33 dsh tools, an 8,379-token medium-effort prompt took 162.27 s to first reasoning with warm weights and an empty prefix cache. After a server restart, the same request reused 8,192 tokens from disk and took 24.04 s including model loading. Switching to high, xhigh, low or off with warm weights reused the same 8,192 tokens and took 5.06–5.30 s. A follow-up after a 174-token Python answer reused 8,575 of 8,606 tokens, including the full answer, and returned its first text in 1.06 s.

For fresh prompts the decoder skips unused intermediate predictions and only finishes the last transformer layer for the final prompt row. Metal uses the largest of 32, 24, 16 or 8 rows that divides the padded batch. In one paired run on a 4,216-token prompt, time fell from 84.36 to 82.92 s. The new path won 25 of 33 chunks. All target KV arrays, draft inputs at FP16 precision, final logits and 32 output tokens matched. These timings include a slower final partial chunk and exclude loading the weights.

### Earlier prompt processing comparison

The decoder still processes prompts in 128-token chunks. A Metal SIMD group now reuses each unpacked weight across 32 tokens when the padded row count is divisible by 32. Other sizes, including eight-token decoding, use the original eight-row layout.

I compared the old and new projections on one 8,077-token prompt from the project's documentation and code. Both decoders shared warm weights, built their own caches from scratch and alternated which ran first on each chunk. The table shows cumulative prompt time at each checkpoint, excluding tokenization, model loading and correctness checks.

| Tokens processed | Before | After | Throughput gain |
| ---: | ---: | ---: | ---: |
| 1,024 | 20.86 s | 19.37 s | 7.6% |
| 2,048 | 41.76 s | 38.88 s | 7.4% |
| 4,096 | 85.22 s | 79.26 s | 7.5% |
| 8,077 | 169.64 s | 158.77 s | 6.8% |

Every full chunk was faster. The final 13-token chunk took 14 ms longer. All 64 chunks produced identical logits, draft features and KV caches. The subsequent 108 output tokens matched across 21 rounds.

With the original single-entry cache, a 2,104-token follow-up reused 2,048 tokens and returned its first text in **1.26 s**. Repeating the follow-up took 1.20 s. After an unrelated request cleared the prefix, the same follow-up took **39.86 s** to first text. All 64 streamed text chunks matched across the three runs.

### Earlier multi-turn tests before tool schemas were included

With the two-entry cache, I replayed a dsh chat through its streaming adapter and inserted its automatic title request between turns. In direct mode the first turn processed 1,642 tokens and produced 99. The follow-up reused **1,536 of 1,763** prompt tokens, processed 227 and returned its first text in **4.58 s**. The adapter's `cacheReadTokens` matched the server's cached token count.

At `low` effort with the model already loaded, the same 1,790-token arithmetic prompt took **36.79 s** to first text without a cached prefix and **4.24 s** on repeat after a title request. The answer and reasoning token count matched. The repeat reused 1,664 tokens, as did a new 1,813-token follow-up that returned its first text in **4.41 s**.

### Long-context decoding on this 24 GB M2

Each target KV head serves 16 query heads. When an eight-row block needs a tree or sliding-window mask, the decoder groups those queries into one matrix per KV head. The drafter, ordinary causal attention and larger prompt batches still use MLX's built-in attention.

With synthetic inputs and all 52 layers' actual cache lengths, median attention time per branching round fell from 45.6 to 17.7 ms at 4,096 cached tokens and from 60.9 to 24.2 ms at 8,064. The 39 local layers keep 2,047 past tokens each. The other 13 use the entire history.

For the full-model comparison, each prompt started with a prefix from this project's README and source files. The Python binary search and sky explanation requests from `bench.py` added 51 and 43 tokens respectively. Both decoders shared weights and the precomputed prefix, then generated independently for up to 128 tokens. They alternated which ran first each round and reversed the order on a second pass.

Rates pool both passes. They exclude prompt processing and the first token, and include the first draft round. Compare within each cell because the prefix also affects the answer and how many drafts the model accepts.

| Prefix tokens | Python tok/s before → after | Prose tok/s before → after |
| ---: | ---: | ---: |
| 1,024 | 25.43 → 25.24 (−0.8%) | 10.84 → 11.25 (+3.8%) |
| 2,048 | 17.55 → 18.60 (+6.0%) | 8.08 → 8.62 (+6.7%) |
| 4,096 | 22.09 → 22.97 (+4.0%) | 9.02 → 9.81 (+8.7%) |
| 7,936 | 21.09 → 21.90 (+3.8%) | 8.36 → 9.21 (+10.1%) |

All 806 output tokens and 195 round boundaries matched in each pass. At prefixes of 2,048 tokens and up, the new decoder won 297 of 304 paired rounds. Python gained 4.7% and prose gained 8.6% overall at those lengths. Excluding the first draft round, when the drafter processes its initial history, the gains were 5.7% and 9.1%.

<details>
<summary>Earlier optimization benchmarks and methodology</summary>

### Decoder simplification

On this 24 GB M2 the simplified decoder averaged **28.06 tok/s on code** and **11.59 tok/s on prose**. The previous version averaged 27.93 and 11.58 tok/s in the same run. All 691 generated tokens and 184 verification rounds matched. These differences are within normal timing variation.

The two decoders shared weights and alternated which ran first each round. This measured warm decoding after the first token on two complete code answers, the full sky explanation, and 64 tokens each on five other prose prompts.

### Feed-forward and draft selection on this 24 GB M2

MLX compiles the feed-forward block. A single Metal dispatch computes each target token's scale, rounds its activations, and sums the rounded values in groups of 256. The drafter uses the original FP16 activations. To find its 16 best candidates, it ranks groups of 64 scores by their maximum. The best 16 groups contain all the candidates needed for the final selection. Sorting the retained groups by index preserves vocabulary order for ties.

In isolated tests, the time for 52 feed-forward calls fell from 145.6 to 136.0 ms. This estimate doubles the median time for 26 calls using four real layers and synthetic inputs. The optimized block won 30 of 31 pairs. Draft selection on seven rows of 202,048 scores fell from 3.33 to 0.43 ms, winning 40 of 41 pairs. Changes to the projection shader itself showed no consistent improvement in repeat runs.

For the full model I ran the old and new tree decoders with the same weights, alternating which went first on each round. Both ran the two code prompts and the sky prompt to completion, plus 64 tokens each on the other five prose prompts listed below. All 691 visible token IDs and all round boundaries matched. Timings exclude warm-up and the first token of each response. A cold start can include extra shader compilation.

| Workload | Before tok/s | After tok/s | Gain |
| --- | ---: | ---: | ---: |
| Python binary search | 25.96 | 27.40 | 5.5% |
| JavaScript LRU cache | 27.36 | 28.17 | 2.9% |
| Both code prompts | 26.63 | 27.77 | 4.3% |
| Six prose prompts | 11.15 | 11.62 | 4.3% |

The optimized decoder was faster in 172 of 184 paired rounds. Mean round time fell from 247.4 to 237.3 ms. Compare columns within each experiment, since sustained load and the prompts affect absolute rates.

### Earlier speculative decoding comparison

The drafter scores 16 candidates per position, conditioned on the preceding candidate. A small priority queue expands the most likely prefixes until the eight verification rows are full. A score temperature of 1.5 controls branching. The API temperature only controls token sampling by the main model. Each branch sees its ancestors and the committed history. A straight chain uses ordinary causal attention.

I compared this with the previous single chain, using the same weights and optimized Metal kernel in one process. I alternated the order of the two decoders and reversed it for a second pass. Each prose prompt had a 64-token limit. Both code prompts ran to completion. Speeds pool visible tokens and elapsed decode time after the first token. Acceptance counts matched draft tokens out of seven per round, excluding the last round of each response because it can end early.

| Prompt | Accepted, before → after | Rounds per pass | Decode tok/s, before → after |
| --- | ---: | ---: | ---: |
| Sky explanation | 24.2% → 27.9% | 24 → 22 | 10.04 → 10.59 |
| Bookstore mystery | 11.0% → 18.5% | 36 → 28 | 5.48 → 7.53 |
| Stack vs. queue | 43.8% → 54.8% | 16 → 13 | 12.94 → 16.74 |
| Thank-you email | 16.8% → 22.0% | 29 → 25 | 7.61 → 8.96 |
| Harbor description | 11.8% → 18.0% | 35 → 28 | 5.98 → 7.61 |
| Tides explanation | 23.0% → 28.6% | 24 → 21 | 9.29 → 10.15 |
| **All six prose prompts** | **19.0% → 25.4%** | **164 → 137** | **7.84 → 9.55** |
| Python binary search | 76.8% → 80.7% | 25 → 24 | 20.76 → 24.01 |
| JavaScript LRU cache | 81.6% → 81.6% | 22 → 22 | 26.43 → 27.70 |

Prose decoding was 21.8% faster overall. The first pass went from 9.07 to 11.27 tok/s and the slower second pass from 6.90 to 8.28 tok/s. The round counts repeated exactly. Visible prose tokens per round increased from 2.30 to 2.76, and rounds accepting no guesses fell from 32.3% to 11.5%. Code saved one round in total, so its wall-clock gain is mostly timing variation.

All 64-token excerpts and both complete code answers matched token for token. I chose 64 tokens after a longer pilot showed changes in three of the six prose answers, starting after 73, 79 and 90 matching tokens. The changes included punctuation in the tides answer and wording in the harbor and queue answers. The target still decides each token. MLX attention can round differently when masks and round boundaries change, so longer greedy responses can differ.

I also ran `bench.py` against the live server. The full responses matched across versions. The sky prompt saw a smaller gain than the six-prompt average, and the new runs ranged from 9.48 to 11.26 tok/s. The figures below compare three-run medians before and after branching. The earlier runs used the same optimized Metal kernel.

| Streaming API | Chain tok/s | Tree tok/s |
| --- | ---: | ---: |
| Sky explanation | 10.41 | 10.63 |
| Python binary search | 24.47 | 24.59 |
| JavaScript LRU cache | 26.67 | 26.20 |

### Down projection before tree verification

The loader packs each 32×32 tile once. Each lane reads four adjacent words and reuses the same activation pair across four 8-channel strips. Metal specializes the matrix dimensions and unrolls the inner loop. The server uses the same 32-channel shader for all projections, with the original accumulation order.

| Measurement | Before | After | Latency reduction |
| --- | ---: | ---: | ---: |
| Down, standalone GPU kernel | 1.153 ms | 0.880 ms | 24% |
| Down, full MLX call, 8 rows | 1.303 ms | 0.993 ms | 24% |
| Down, full MLX call, 128 rows | 19.770 ms | 14.139 ms | 28% |
| Gate or up, standalone GPU kernel | 0.954 ms | 0.844 ms | 12% |

The standalone benchmark uses synthetic input and GPU timestamps. All 12 variants passed the CPU reference checks. For the 8-row MLX comparison, I alternated the old and new code in randomized order for 62 pairs of batches. Each batch ran 12 projections using six real target layers and seeded inputs. The medians include activation quantization and synchronization, with one-time weight packing excluded. The optimized version won every pair and matched the original outputs exactly.

### Local API before and after kernel tuning

Medians of three runs per version using `bench.py` after its warm-up prompt. Decode speed excludes time to first text. The server uses greedy decoding with seven proposals per round. The timings include the effects of the shared shader on the other projections.

| Prompt | Before tok/s | After tok/s | Decode gain | First text, before → after | Total, before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python binary search | 21.45 | 24.47 | 14.1% | 1.02 → 0.83 s | 8.20 → 7.13 s |
| JavaScript LRU cache | 23.24 | 26.67 | 14.8% | 0.82 → 0.67 s | 7.20 → 6.22 s |
| Sky explanation | 9.15 | 10.41 | 13.8% | 0.82 → 0.67 s | 8.03 → 7.01 s |

Each prompt produced identical text across all six runs. Re-encoding with the model tokenizer confirmed the streamed counts of 155, 149 and 67 tokens respectively. The prose results varied most, ranging from 9.02 to 10.46 tok/s with the optimized kernel.

Under memory pressure the first response can take much longer. An earlier run took 29 s to first text and had a sampled process footprint of 16.68 GB. The server has no hard memory cap.

### Original decoder profile before kernel tuning

In a separate greedy run I timed the decoder directly and synchronized once after drafting to separate the two stages. All three original responses matched the HTTP benchmark exactly. The table counts visible tokens after the first token, which comes from prompt processing. The match percentage counts accepted guesses out of seven per round, excluding the final round because generation can stop mid-block.

| Prompt | Rounds | Visible tokens/round | Draft guesses accepted | Median round | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python binary search | 25 | 6.16 | 77% | 270 ms | 22.0 |
| JavaScript LRU cache | 22 | 6.73 | 82% | 265 ms | 25.3 |
| Sky explanation | 25 | 2.64 | 24% | 268 ms | 9.8 |
| Copy that same explanation | 9 | 7.33 | 100% | 266 ms | 27.1 |
| Stack vs. queue explanation | 43 | 2.95 | 29% | 266 ms | 11.0 |
| Bookstore mystery opening | 50 | 1.82 | 12% | 269 ms | 6.7 |

Each round originally cost about 45 ms to draft and 220–225 ms to verify and commit. At the first mismatch, the main model supplies a correction and the rest of the guesses are discarded. Copying the same 67-token paragraph required far fewer rounds because the draft was easier to predict. These are individual short prompts, so the rates depend on the text.

The 52 target feed-forward blocks alone took a median 166.5 ms in five isolated runs with the real weights and synthetic eight-row inputs. That made the feed-forward projections the first optimization target.

The current Metal shader always computes tiles of eight. In a one-pass width sweep, Python ran at 13.3, 22.0 and 16.8 tok/s for widths 4, 8 and 16. The sky prompt ran at 8.5, 9.8 and 5.0 tok/s. Width 4 pads to eight rows. Width 16 needs two tiles and took roughly twice as long per round. These are directional comparisons. The width-4 Python response changed variable names, and the width-16 explanation changed its last sentence. The server keeps width 8.

</details>
