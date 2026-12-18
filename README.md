<h1 align="center">Mistral 5 Nano (NemoChonk 95B-A7B) on one DGX Spark</h1>

<p align="center">
  <img src="assets/banner-gb10-bb041239.png" alt="Mistral 5 Nano on one DGX Spark. Greedy code reached 41.68 tok/s on one stream and 95.90 tok/s across four. Cold prefill reached 2,520 tok/s on 19,105 tokens. Cached time to first token was 85.66 ms. Sampled code averaged 40.78 tok/s with top_p=1.0, up 17.3% from top_p=0.95." width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/CUDA-13.0_%7C_DGX_Spark_(sm__121)-76B900.svg" alt="CUDA 13.0 DGX Spark sm_121" />
  <img src="https://img.shields.io/badge/Context-512K_x_8_Slots_(FP8_KV)-orange.svg" alt="Context 512K x 8 Slots" />
  <img src="https://img.shields.io/badge/Weights-MXFP4_MoE_%2B_MTP3-FFAF00.svg" alt="MXFP4 MoE + MTP3" />
</p>

Serve [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one NVIDIA DGX Spark (GB10, `sm_121`). The model has 95.2B parameters, with 6.7B active per token. Both backends use native MXFP4 experts, three-token speculative decoding and a default context of 524,288 tokens across eight slots.

- **TensorFold** is the default. The [native Zig and CUDA engine](https://github.com/davidkinnes/TensorFold/tree/feat/mistral5) supports [function calls](#native-function-calls) in JSON and streaming chat completions. Choose it for interactive generation and repeated prompts.
- **vLLM** runs Mistral's fork in Docker with a [GB10 patch for Humming](patches/0001-sm12x-mxfp4-routed-experts.patch). Choose it for `/v1/responses` or [long first-time prompts](#prefill).

**Long-context recall** depends on the attention mode. TensorFold allocates 512K positions per slot, but its default sparse attention uses only the most recent 2,048 positions. For retrieval from earlier in a prompt, use vLLM or try [experimental learned attention](#learned-attention).

[Quick start](#quick-start) · [Performance](#performance) · [Rebuild and benchmark](#rebuild-and-benchmark) · [Live telemetry](#4-live-telemetry-backendtensorfold)

## Performance

All figures are from one NVIDIA DGX Spark (GB10 `sm_121`, BIOS `5.36_0ACUM028`, driver `580.178.04`, CUDA `13.0`, 123 GiB usable RAM) serving a 524,288-token context across 8 slots. Throughput is in tokens per second.

### Sampled code with MTP

For single-stream sampled generation, set `top_p=1.0` to enable TensorFold’s three-token speculative decoding. Omitting `top_p` uses the server default of `0.95`, which skips MTP when `temperature > 0`. Greedy decoding already uses MTP on a single stream.

On the same code prompt, changing this request setting increased mean decode speed from **34.77 to 40.78 tok/s (+17.3%)**. Both settings used the same server binary, `temperature=1.0` and `min_p=0.005`. Changing `top_p` also changes which tokens can be sampled, so the generated text can differ.

| Comparison | Default `top_p=0.95` | `top_p=1.0` | Change |
|---|---:|---:|---:|
| First run | 34.96 tok/s | 38.99 tok/s | +11.5% |
| Repeat | 34.58 tok/s | 42.56 tok/s | +23.1% |
| All eight requests | 34.77 tok/s | **40.78 tok/s** | **+17.3%** |

Each comparison used four 128-token completions in the order default, 1.0, 1.0, default. Rates exclude the first token. TensorFold accepted 288 of 675 drafts (42.7%) at `top_p=1.0` and drafted none at the default. The banner shows the mean across four requests per setting on this one prompt. See the [per-request measurements](benchmarks/gb10-sampled-mtp.json).

Run the comparison against an idle TensorFold server with the following command.

```bash
python3 scripts/tensorfold_bench.py --compare-mtp --url http://127.0.0.1:8888/v1
```

### Current TensorFold build

The [prefill patch](patches/0003-tensorfold-prefill.patch) builds on the first GB10 optimizations. Each column below comes from a fresh process on the same Spark, with the same prompts, 8 slots and recent-window attention. These are single runs. The small decode differences do not establish a speedup.

| Workload | First GB10 build | Current build | Change |
|---|---:|---:|---:|
| Cold prefill, 2,361 tokens | 2,062 tok/s | **2,249 tok/s** | +9.0% |
| Cold prefill, 9,529 tokens | 2,304 tok/s | **2,435 tok/s** | +5.7% |
| Cold prefill, 19,105 tokens | 2,383 tok/s | **2,520 tok/s** | +5.8% |
| Edited prompt, 9,530 tokens, time to first token | 4,190 ms | **801 ms** | 80.9% lower |
| Exact repeat, 9,529 tokens, time to first token | 85.17 ms | 85.66 ms | +0.49 ms |
| Greedy code, 1 stream × 256 tokens | 41.81 tok/s | 41.68 tok/s | −0.3% |
| Greedy code, 4 streams × 128 tokens, aggregate | 96.26 tok/s | 95.90 tok/s | −0.4% |

The edited request reused 8,192 tokens. All four edit-and-undo cycles reproduced the same pair of responses, including the original cold response. The new build sums routed expert outputs in a fixed order. This changes floating-point rounding. The two builds produced different streamed text fingerprints on the 9,529-token and 19,105-token prompts. Short code and prose outputs matched across builds.

After restarting the service, all tested greedy fingerprints matched the isolated run of the new build. The service measured 2,517 tok/s on the 19,105-token prompt, 781 ms to first token after the edit and 84 ms on the exact repeat.

### First GB10 build

The first GB10 comparison used [patch 0002](patches/0002-tensorfold-gb10.patch) on TensorFold [2b3f6355](https://github.com/davidkinnes/TensorFold/commit/2b3f6355fca961f380ed31f7d34ddc76b35cccf0). The baseline used the same commit without that patch, with the same context, slot count and request sequence. Measured with `scripts/tensorfold_bench.py`.

| Workload | Before | After | Change |
|---|---:|---:|---:|
| Greedy code, 1 stream × 256 tokens | 40.58 tok/s | **41.74 tok/s** | +2.9% |
| Greedy prose, 1 stream × 128 tokens | 42.43 tok/s | **43.91 tok/s** | +3.5% |
| Greedy code, 4 streams × 128 tokens, aggregate | 93.92 tok/s | **96.33 tok/s** | +2.6% |
| Cold prefill, 2,361 tokens | 1,898 tok/s | **2,029 tok/s** | +6.9% |
| Cold prefill, 9,529 tokens | 2,163 tok/s | **2,301 tok/s** | +6.4% |
| Cold prefill, 19,105 tokens | 2,244 tok/s | **2,385 tok/s** | +6.3% |
| Identical 9,529-token prompt, time to first token | 4,522 ms | **85 ms** | 53× faster |
| Follow-up turn, 9,529 cached tokens and 25 new tokens, time to first token | 266 ms | **222 ms** | 16.4% lower |

Single-stream decode starts after the first token. Four-stream throughput includes prompt processing and measures all completions over wall time. Cold prefill uses server processing time with zero cached tokens. The 85 ms repeat restored all 9,529 tokens. Changes use unrounded measurements.

An isolated comparison with fresh processes also improved cold prefill by 6.0–6.8% and single-stream code decode by 2.6%. Greedy output fingerprints matched before and after the patch within each comparison. Two long prompts produced different greedy outputs between the live and isolated environments on both builds. The benchmark hashes streamed text fragments, so it cannot establish bitwise equality of logits.

### TensorFold and vLLM

Both backends generated 256 completion tokens per stream over streaming SSE, measured with `scripts/parity_bench.py`. The TensorFold column uses the build **without** the GB10 patches. Single-stream greedy output matched the vLLM reference token for token in this comparison.

#### Decode

Aggregate throughput across all streams, and time to first token (TTFT). Sampled runs use `temperature=1.0`, `min_p=0.005`; greedy runs use `temperature=0`.

| Workload | Streams | TensorFold | TensorFold TTFT | vLLM | vLLM TTFT |
|---|---:|---:|---:|---:|---:|
| Sampled code | 1 | **37.3 tok/s** | **204 ms** | 20.4 tok/s | 518 ms |
| | 2 | **56.8 tok/s** | **321 ms** | 40.5 tok/s | 659 ms |
| | 4 | **85.2 tok/s** | **614 ms** | 66.7 tok/s | 1,081 ms |
| Sampled prose | 1 | **34.3 tok/s** | **236 ms** | 13.6 tok/s | 4,213 ms |
| | 2 | **57.0 tok/s** | **350 ms** | 33.9 tok/s | 668 ms |
| | 4 | **86.4 tok/s** | **674 ms** | 59.4 tok/s | 1,055 ms |
| Greedy code | 1 | **39.2 tok/s** | **202 ms** | 23.6 tok/s | 446 ms |
| | 2 | **61.6 tok/s** | **320 ms** | 43.2 tok/s | 684 ms |
| | 4 | **97.6 tok/s** | **615 ms** | 74.0 tok/s | 1,040 ms |

#### Prefill

| Prompt | TensorFold | TensorFold TTFT | vLLM | vLLM TTFT |
|---|---:|---:|---:|---:|
| Cold, 2,361 tokens | 1,755 tok/s | 1.3 s | **1,775 tok/s** | 1.3 s |
| Cold, 9,529 tokens | 2,112 tok/s | 4.5 s | **2,689 tok/s** | **3.5 s** |
| Cold, 19,105 tokens | 2,218 tok/s | 8.6 s | **4,085 tok/s** | **4.7 s** |
| Follow-up turn, 9,554 tokens with the prefix already seen | **35,713 tok/s** | **0.27 s** | 11,060 tok/s | 0.9 s |

TensorFold decodes faster at every concurrency tested and resumes a conversation it has already seen in a fraction of a second. vLLM processes long first-time prompts faster, and the gap grows with prompt length.

#### Startup and footprint

| Metric | TensorFold | vLLM |
|---|---:|---:|
| Cold startup | **about 20 s** | about 3 min (5–6 min on first launch) |
| System RAM used | **78 GiB** (44 GiB free) | 108 GiB (13 GiB free) |

### GB10 optimizations

The native build applies [patch 0002](patches/0002-tensorfold-gb10.patch) and [patch 0003](patches/0003-tensorfold-prefill.patch) to a temporary copy of TensorFold's
`feat/mistral5` sources. It unpacks FP4 weights with register lookups during prefill and shared memory during
decode. It skips attention and expert work when the draft model only needs to refresh its KV cache.
An exact prompt match can restore the saved final hidden state and run the output head again with the new
sampling settings. The existing snapshot threshold of 64 tokens still applies.

The prefill kernel converts each accessible FP8 key and value to BF16 once per layer and chunk. Smaller matrix multiplication buckets reduce padding for partial chunks. Each slot retains one extra checkpoint at the last full chunk before the prompt ends. On a miss, the scheduler chooses the least recently used idle slot. Active streams get a decode round between 4,096-token chunks, so a long prompt can still pause them for the duration of a chunk. KV warmup also preserves the target hidden state when a chunk contains just one token.

### Learned attention

After rebuilding, start with `TENSORFOLD_LEARNED_DSA=1 ./start.sh` to let the target model rank all causal keys and select up to 2,048 positions per query. The draft model still uses the recent window. The experimental path needs about 8 GiB extra for index keys at 512K × 8 slots, plus scratch space. Scoring work grows quadratically with prompt length. Run `python3 scripts/tensorfold_bench.py --recall-only` on a fresh server in each mode to compare recall.

In a single passphrase test, learned selection returned the correct answer at 440, 2,465 and 6,110 tokens. The default returned the correct answer at 440, a wrong answer at 2,465 and no final answer within 96 generated tokens at 6,110. At 6,110 tokens, server prefill took 4.53 seconds with learned selection and 2.53 seconds with the recent window. This small test does not establish 512K recall or parity with vLLM.

### Rebuild and benchmark

To compare unpatched TensorFold with both patches enabled, run each build on an idle GPU with the server stopped during compilation. The optional GPU checks cover packed FP4 values and compare six learned selection cases against a CPU stable sort. The benchmark runs the longest prompt first to keep the shorter measurements cold.

```bash
TENSORFOLD_GB10_PATCH=0 ./scripts/prepare-tensorfold.sh
./start.sh
python3 scripts/tensorfold_bench.py > baseline.jsonl
./stop.sh
TENSORFOLD_GB10_PATCH=1 TENSORFOLD_CHECK_FP4=1 TENSORFOLD_CHECK_DSA=1 ./scripts/prepare-tensorfold.sh
./start.sh
python3 scripts/tensorfold_bench.py --check-edits > tuned.jsonl
```

The combined build was verified on TensorFold [152b6032](https://github.com/davidkinnes/TensorFold/commit/152b6032a873569beff4ec23c98a9cece6e025c4), which includes [PR #1](https://github.com/davidkinnes/TensorFold/pull/1). The performance table above predates the tool-calling merge. The preparation script follows `feat/mistral5` and applies both local patches to a temporary copy.

Existing installations need to rerun `scripts/prepare-tensorfold.sh` to rebuild. Set
`TENSORFOLD_GB10_PATCH=0` for an unpatched branch or if a newer checkout has incompatible changes.

To reproduce the backend comparison, run this against either backend:

```bash
python3 scripts/parity_bench.py --url http://127.0.0.1:8888/v1          # decode at 1, 2 and 4 streams, then prefill
python3 scripts/parity_bench.py --url http://127.0.0.1:8888/v1 --skip-prefill
```

---

## Quick Start

### Prerequisites

- **Hardware:** 1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)
- **TensorFold** requires Git, the CUDA 13.0+ toolkit with `nvcc`, and Zig 0.17.0. The preparation script downloads Zig if needed.
- **vLLM** requires Docker with NVIDIA Container Toolkit and an NVIDIA 580.x or newer driver.
- **Storage** includes about 58 GiB for model weights. Allow about 90 GB total for the Docker backend and its caches.

### 1. Clone & Start

```bash
git clone https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark.git
cd NemoChonk-Nano-95B-DGX-Spark
cp .env.sample .env   # optional: customize PORT, CONTEXT, MODEL_DIR, API_KEY
./start.sh
```

On first launch, `./start.sh` runs [the TensorFold build script](scripts/prepare-tensorfold.sh) and downloads the weights if needed. Set `MODEL_DIR` in `.env` to reuse an existing checkpoint. For an existing TensorFold installation, [rebuild](#rebuild-and-benchmark) to pick up the GB10 optimizations.

For the Docker backend, set `BACKEND=vllm` in `.env`. The first launch builds the patched image and caches FlashInfer kernels, so it takes longer than later starts ([startup times](#startup-and-footprint)).

### 2. Stop, Restart & Status

```bash
./start.sh status     # container state + /v1/models
./start.sh restart    # graceful stop + fresh start
./stop.sh             # graceful stop (unlinks /dev/shm cleanly)
```

### 3. Query the Server

Mistral recommends **`temperature=1.0`, `top_p=1.0`, `min_p=0.005`** and explicit `reasoning_effort` (`"low"`, `"high"`, or `"max"`):

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005
  }'
```

A shorter decode-only benchmark:

```bash
python3 scripts/bench.py --url http://127.0.0.1:8888/v1 --streams 1,2,4
```

#### Native function calls

Send OpenAI-style `tools` to `/v1/chat/completions` with `tool_choice` set to `auto` or `none`. Required and named choices return HTTP 400. When the model requests a function, the server returns `finish_reason: "tool_calls"` and the function name, call ID and JSON arguments. Streaming clients receive tool deltas once the complete set of calls has been validated.

Your client decides whether to execute the function. To continue the conversation, append the assistant message with its `tool_calls`, then a `role: "tool"` message with the matching `tool_call_id` and result.

The following check uses a simulated weather result and makes no external weather requests.

```bash
python3 scripts/check_tensorfold_tools.py --url http://127.0.0.1:8888/v1
```

### 4. Live Telemetry (`BACKEND=tensorfold`)

The server reports decode and prefill throughput the way upstream TensorFold (`tensorfold-native`) does, so SparkDash and any Prometheus scraper read it without an adapter. The process is named `tensorfold-mistral5`, which is what `nvidia-smi` and SparkDash show as the engine.

| Endpoint | What it reports |
|---|---|
| `GET /health` → `live` | `decode_tokens_per_second`: tokens landed in the last **2 s** ÷ 2 (drops to `0` two seconds after the last token). `prefill_tokens_per_second`: computed (cache-restored tokens excluded) prompt tokens ÷ prompt-pass seconds of the last finished prefill, shown for 2 s. Also `connections`, `waiting`, `max_batch_size`, `streams`, `pool_tokens`. |
| `GET /v1/load` | `lanes`, `running`, `waiting`, `requests_started`, `tokens.{prefill_compute,prefill_cache,decode}` and `busy_us.{prefill,decode}` — counted as the work happens. |
| `GET /metrics` | Prometheus text, `tensorfold:` prefix. Finished-request totals: `prompt_tokens_total`, `prompt_tokens_cached_total`, `generation_tokens_total`, and `_sum`/`_count` pairs for `request_prefill_seconds`, `request_decode_seconds`, `request_time_per_output_token_seconds`, `time_to_first_token_seconds`, `request_latency_seconds`. Live: `lanes`, `requests_running`, `requests_waiting`, `generation_tokens_running`, `decode_rounds_total`, `scheduler_tokens_total{mode=…}`, `prefill_busy_seconds_total`, `mtp_drafted_total`, `mtp_accepted_total`. |

```bash
curl -s http://127.0.0.1:8888/health | python3 -c 'import json,sys; print(json.load(sys.stdin)["live"])'
# {'connections': 1, 'waiting': 0, 'decode_tokens_per_second': 38.5, 'prefill_tokens_per_second': 0.0}
```

Average rates over any interval come from differencing two `/metrics` scrapes:

- **Completed decode tok/s per stream** = Δ`request_time_per_output_token_seconds_count` ÷ Δ`request_time_per_output_token_seconds_sum`
- **Completed prefill tok/s (computed)** = (Δ`prompt_tokens_total` − Δ`prompt_tokens_cached_total`) ÷ Δ`request_prefill_seconds_sum`

---

## Why the `sm_121` Patch & Flags Are Needed

Running Mistral's upstream vLLM fork unmodified on a DGX Spark (GB10, compute capability `12.1`) hits four issues that this recipe handles out of the box:

1. **Missing `SM12x` MoE dispatch (`patches/0001-sm12x-mxfp4-routed-experts.patch`):** Upstream `mxfp4_routed_experts.py` only routes `SM90` (Hopper) to `Mxfp4MoEMethod` and falls through to `FlashInferCuteDSLMxfp4Experts` (`SM100`/`SM103` only) for everything else. Adding `current_platform.is_device_capability_family(120)` routes GB10 to `Mxfp4MoEMethod`.
2. **`--moe-backend humming`:** Mistral 5 uses a non-gated `CLAMPED_RELU2_NO_MUL` activation that Marlin does not support; `HummingIndexedExperts` supports both `SM121` and `CLAMPED_RELU2_NO_MUL`.
3. **`runai-model-streamer` + `humanize`:** Upstream `fp8_scales.py` imports `runai_model_streamer` even on 1× GPU with `--load-format mistral`, so `docker/Dockerfile` installs both (`--no-deps` so `cu130` PyTorch is untouched).
4. **`--language-model-only` (on driver `580.x` / CUDA 13.0):** The precompiled vLLM wheel's Pixtral vision FlashAttention kernel is compiled with newer PTX than driver `580.178.04` accepts (`cudaErrorUnsupportedPtxVersion`). Passing `--language-model-only` skips Pixtral profiling and runs the full 95B language model + MTP=3 cleanly. Set `LANGUAGE_MODEL_ONLY=0` in `.env` once your host driver supports the newer PTX (or pass `--mm-encoder-attn-backend TORCH_SDPA`).

---

## DGX Spark Memory Tuning (Recommended)

From the [NVIDIA DGX Spark Porting Guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/optimization.html):

1. **Reclaim +1.5 GiB via Display Reserved Memory (`Auto`):** On headless Sparks with UEFI BIOS `5.36_0ACUM028`+ (`fwupdmgr update`), you can drop the default 2 GB display reservation to `Auto` (`512 MiB`), raising usable RAM from `121 GiB` → **`123 GiB`**:
   ```bash
   sudo chattr -i /sys/firmware/efi/efivars/NvidiaDispFrmSizeRequest-284e19b9-235f-4aab-ae4c-190456d1bd76 2>/dev/null || true
   printf '\x07\x00\x00\x00\x00' | sudo tee /sys/firmware/efi/efivars/NvidiaDispFrmSizeRequest-284e19b9-235f-4aab-ae4c-190456d1bd76 >/dev/null
   sudo reboot
   ```
2. **Flush page cache before launch (`DROP_CACHES=1`):** On UMA systems, `cudaMemGetInfo` does not count reclaimable Linux page cache. `start.sh` automatically runs `sync && echo 3 > /proc/sys/vm/drop_caches` before starting vLLM so you start with ~0 B swap and full KV headroom.

---

## Gotchas

- **Reverse proxies / OpenAI routers injecting `chat_template_kwargs`:** Mistral's tokenizer (`--tokenizer-mode mistral`) rejects `chat_template` / `chat_template_kwargs` with HTTP 400 (`chat_template is not supported for Mistral tokenizers`). Configure your proxy to use `reasoning_effort` (`low`/`high`/`max`) instead of `chat_template_kwargs.enable_thinking`.
- **1M context (`CONTEXT=1048576`):** Fits inside the `~44.6 GiB` FP8 KV pool on a dedicated 123 GiB Spark (`524288` is the default for comfortable concurrency).
- **Port exposure.** The native TensorFold server binds to all interfaces and does not enforce `API_KEY`. Restrict access with a firewall or an authenticated reverse proxy. The `HOST` and `API_KEY` serving options apply to vLLM.

---

## Credits

- **Model & vLLM fork:** [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) & NVIDIA Nemotron Coalition ([`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview))
- **Inference & kernels:** [vLLM](https://github.com/vllm-project/vllm), FlashInfer, Humming kernels
- **Recipe structure & DGX Spark inspiration:** [Mia's AI Lab](https://mia-ai.net/)
