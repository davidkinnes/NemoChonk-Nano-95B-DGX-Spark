<h1 align="center">Mistral 5 Nano (NemoChonk 95B-A7B) on one DGX Spark</h1>

<p align="center">
  <img src="assets/banner-gb10-68afafdd.svg" alt="TensorFold NVFP4 on one DGX Spark with six slots, Tensor Core learned DSA and native SM121a NVFP4 Tensor Core prefill. Greedy code 40.15 tok/s, six streams 117.48 tok/s total, cold prefill 2,773 tok/s at 19,105 tokens and repeat latency 84.93 ms." width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/CUDA-13.0_%7C_DGX_Spark_(sm__121)-76B900.svg" alt="CUDA 13.0 DGX Spark sm_121" />
  <img src="https://img.shields.io/badge/TensorFold-NVFP4_experts_%2B_FP8_trunk_and_head-FFAF00.svg" alt="TensorFold with NVFP4 experts, FP8 trunk and head" />
</p>

Run [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one NVIDIA DGX Spark. The default is **TensorFold with [sojufx NVFP4 experts](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4), an FP8 trunk and an FP8 output head**. It serves the same model ID, `NemoChonk-Nano-95B-A7B-Preview`, with 1,048,576 tokens of context, six slots and learned sparse attention enabled.

[Quick start](#quick-start) · [Backend and model selection](#backend-and-model-selection) · [Performance](#performance) · [Rebuild and benchmark](#rebuild-and-benchmark) · [Telemetry](#4-live-telemetry-backendtensorfold)

## Backend and model selection

The backend and checkpoint are independent. These examples start a stopped server.

| Command | Engine | Expert weights |
|---|---|---|
| `./start.sh` | **TensorFold** | **NVFP4** |
| `MODEL_VARIANT=original ./start.sh` | TensorFold | Original MXFP4 |
| `BACKEND=vllm ./start.sh` | vLLM in Docker | NVFP4 |
| `BACKEND=vllm MODEL_VARIANT=original ./start.sh` | vLLM in Docker | Original MXFP4 |

Use `MODEL_VARIANT=original ./start.sh restart` to switch checkpoints within TensorFold. Return with `MODEL_VARIANT=nvfp4 ./start.sh restart`. When changing engines, stop the current one first (`./stop.sh` for TensorFold or `BACKEND=vllm ./stop.sh` for vLLM). Save the desired settings in `.env` to make them persistent. Shell variables take precedence.

- **TensorFold** uses [native Zig and CUDA](https://github.com/davidkinnes/TensorFold/tree/feat/mistral5). Both variants quantize the main linear projections and output head to FP8 at load. [Patch 0004](patches/0004-tensorfold-nvfp4.patch) reads the NVFP4 codes, E4M3 block scales and FP32 matrix multipliers for both target and MTP experts. This repack duplicates each scale across two adjacent blocks of 16. TensorFold checks every pair and stores one copy. Other NVFP4 layouts with unequal pairs are rejected.
- **vLLM** uses [sojufx’s SM121 vLLM and FlashInfer patches](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark/tree/354e904aefd3199fabe2256cf8b43ddded04148d) for NVFP4. The recipe selects `NEMO_TRUNK=fp8`, `NEMO_FP8_HEAD=1`, FlashInfer CUTLASS and one MTP draft token. The original checkpoint uses the [Humming patch](patches/0001-sm12x-mxfp4-routed-experts.patch) and three draft tokens.
- **Attention and sampling** stay independent of the weight format. TensorFold defaults to [learned DSA](#learned-attention) and `top_p=0.95`. It drafts three tokens on eligible single-stream greedy requests. Sampled requests at `top_p=0.95` and concurrent streams use ordinary decoding. `MTP_TOKENS` configures vLLM only.

TensorFold unpacks the experts in its vector decode and BF16 Tensor Core prefill kernels. The vLLM recipe uses a different FP4 activation path. Speeds measured with one engine do not predict speeds on the other.

## Performance

Measured on one DGX Spark (GB10 `sm_121`, driver `580.178.04`, CUDA 13.0, 123 GiB usable RAM).

### TensorFold with Tensor Core learned attention and native SM121a NVFP4 prefill

[Patch 0005](patches/0005-tensorfold-dsa-tc.patch) replaces scalar learned-DSA index scoring and scalar tiled sparse-MQA during prefill with BF16 Tensor Core MMA kernels (`tf_ml5_index_scores_tc` and `tf_ml5_sparse_mqa_indexed_tc`). [Patch 0006](patches/0006-tensorfold-nvfp4-tc.patch) adds native Blackwell `sm_121a` block-scaled FP4 Tensor Core MoE prefill (`mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X.ue4m3`) with pre-quantized `X_fp4` and a fused `ClampedReLU2 → NVFP4` epilogue (`TENSORFOLD_NVFP4_TC=1` by default; set `0` to revert to BF16-unpacked W4A16 prefill). Decode stays on the W4A16 vector path, and the FP8 trunk and output head are unchanged.

Across three fresh restarts on NVFP4 (1,048,576 tokens, six slots, learned DSA enabled):

| Workload | Baseline (scalar DSA, W4A16) | Phase 2 (TC DSA, W4A16, 3-run med) | Phase 3 (TC DSA + Native NVFP4-TC, 3-run med) | Total change |
|---|---:|---:|---:|---:|
| Cold prefill, 2,361 tokens | 1,535.5 tok/s | 2,185.8 tok/s | **2,561.6 tok/s** (1,003 ms TTFT) | **+66.8%** |
| Cold prefill, 9,529 tokens | 1,286.1 tok/s | 2,299.5 tok/s | **2,711.2 tok/s** (3,596 ms TTFT) | **+110.8%** |
| Cold prefill, 19,105 tokens | 1,220.2 tok/s | 2,347.0 tok/s | **2,772.8 tok/s** (6,973 ms TTFT) | **+127.2%** |
| Edited prompt, 9,530 tokens (8K cached) | 1,399.91 ms TTFT | 839.16 ms TTFT | **739.83 ms TTFT** (2,035.6 tok/s) | **−47.2% TTFT** |
| Exact repeat, 9,529 tokens | 85.87 ms TTFT | 86.54 ms TTFT | **84.93 ms TTFT** | −1.1% |
| Greedy code, 1 × 256 | 40.99 tok/s | 39.72 tok/s | **40.15 tok/s** | −2.0% |
| Greedy code, 4 × 128, aggregate | 94.30 tok/s | 93.84 tok/s | **94.43 tok/s** | +0.1% |
| Greedy code, 6 × 128, aggregate | 117.29 tok/s | 116.66 tok/s | **117.48 tok/s** | +0.2% |

Long-context needle retrieval with learned DSA and native NVFP4-TC prefill enabled (cold pass wall-clock throughput):

| Context | Prompt tokens | Cold wall time | Cold throughput | Recall |
|---|---:|---:|---:|---|
| 32K | 32,335 | 13.02 s | **2,482.7 tok/s** | Exact match (`COBALT-3819`) |
| 64K | 64,635 | 24.86 s | **2,600.1 tok/s** | Exact match (`AMBER-9042`) |
| 128K | 129,236 | 53.23 s | **2,428.0 tok/s** | Exact match (`QUARTZ-5174`) |

### TensorFold with learned attention (pre-patch 0005 baseline)

**NVFP4 and MXFP4 performed similarly on TensorFold.** Greedy code reached 40.99 tok/s on the new default and 41.23 tok/s on the original. All six slots together delivered 117.29 tok/s on NVFP4. One run per checkpoint is insufficient to establish a speed advantage.

Both runs used a fresh isolated process, 1,048,576 tokens of context, six slots, learned DSA and the same prompts. [Raw measurements and streamed output fingerprints](benchmarks/gb10-tensorfold-6-slots.json) include the per-stream timings and test outcomes.

| Workload | Original MXFP4 | Default NVFP4 | Change |
|---|---:|---:|---:|
| Greedy code, 1 × 256 | 41.23 tok/s | **40.99 tok/s** | −0.6% |
| Greedy prose, 1 × 128 | 33.18 tok/s | **32.86 tok/s** | −1.0% |
| Sampled code, 1 × 128 | 34.72 tok/s | **34.52 tok/s** | −0.6% |
| Greedy code, 4 × 128, aggregate | 94.82 tok/s | **94.30 tok/s** | −0.5% |
| Greedy code, 6 × 128, aggregate | 117.70 tok/s | **117.29 tok/s** | −0.3% |
| Cold prefill, 2,361 tokens | 1,523.0 tok/s | **1,535.5 tok/s** | +0.8% |
| Cold prefill, 9,529 tokens | 1,286.6 tok/s | **1,286.1 tok/s** | −0.04% |
| Cold prefill, 19,105 tokens | 1,221.2 tok/s | **1,220.2 tok/s** | −0.1% |
| 9,529-token repeat, time to first token | 84.73 ms | **85.87 ms** | +1.3% |
| Edited prompt, time to first token | 1,392.47 ms | **1,399.91 ms** | +0.5% |
| Follow-up, time to first token | 222.32 ms | **226.32 ms** | +1.8% |

Single-stream decode excludes time to first token. Aggregate throughput divides all generated tokens by wall time, including prompt processing. Cold prefill uses the engine’s processing time with zero cached tokens. The repeat and follow-up reused 9,529 tokens. The edit reused 8,192. Lower times are better. Sampled code used `temperature=1`, `top_p=0.95` and `min_p=0.005`.

**Correctness checks.** Both variants produced identical streamed fingerprints on the tested greedy prompts. The sampled outputs differed. Both passed the edit and undo checks, JSON and streaming tool calls, a simulated tool result and passphrase retrieval at 440, 2,465 and 6,110 tokens. These checks do not establish general quality parity or recall at 1M tokens.

The NVFP4 CUDA test matched all 17,152 CPU reference outputs across W1 and W2 in decode and prefill. The loader verified paired scales for all 29,696 expert matrices, including MTP.

### Historical TensorFold results with recent-window attention

The following older numbers used 524,288 tokens, eight slots and the faster recent-window approximation. Compare only columns within each historical table.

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

### Historical TensorFold and vLLM comparison with MXFP4

Both backends generated 256 completion tokens per stream over streaming SSE, measured with `scripts/parity_bench.py`. The TensorFold column uses the build **without** the GB10 patches. Single-stream greedy output matched the vLLM reference token for token in this comparison.

#### Decode

Aggregate throughput across all streams and time to first token (TTFT). The historical sampled runs used `temperature=1.0`, `top_p=1.0` and `min_p=0.005`. Greedy runs used `temperature=0`.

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

In this historical run, TensorFold decoded faster and vLLM processed long first-time prompts faster. The prompts share a prefix, so the historical streaming timings can include cache reuse.

#### Startup and footprint

| Metric | TensorFold (1M × 8, learned DSA) | TensorFold (512K × 8, recent window) | vLLM |
|---|---:|---:|---:|
| Cold startup | **about 55 s** | **about 20 s** | about 3 min (5–6 min on first launch) |
| System RAM used | **114 GiB** (9 GiB free) | **78 GiB** (44 GiB free) | 108 GiB (13 GiB free) |

### GB10 optimizations

The native build applies [patch 0002](patches/0002-tensorfold-gb10.patch) and [patch 0003](patches/0003-tensorfold-prefill.patch) to a temporary copy of TensorFold's
`feat/mistral5` sources. It unpacks FP4 weights with register lookups during prefill and shared memory during
decode. It skips attention and expert work when the draft model only needs to refresh its KV cache.
An exact prompt match can restore the saved final hidden state and run the output head again with the new
sampling settings. The existing snapshot threshold of 64 tokens still applies.

The prefill kernel converts each accessible FP8 key and value to BF16 once per layer and chunk. Smaller matrix multiplication buckets reduce padding for partial chunks. Each slot retains one extra checkpoint at the last full chunk before the prompt ends. On a miss, the scheduler chooses the least recently used idle slot. Active streams get a decode round between 4,096-token chunks, so a long prompt can still pause them for the duration of a chunk. KV warmup also preserves the target hidden state when a chunk contains just one token.

### Learned attention

`TENSORFOLD_LEARNED_DSA=1` is enabled by default so the target model ranks all causal keys and selects up to 2,048 positions per query. The draft model still uses the recent 2,048-token window (the target model verifies every drafted token, so draft window size does not affect recall). Learned selection needs about 12 GiB extra for index keys at 1M × 6 slots (~8 GiB at 512K × 8 or 1M × 4), plus scratch space, and scoring work grows quadratically with prompt length. Set `TENSORFOLD_LEARNED_DSA=0` to revert to the recent-window approximation. Run `python3 scripts/tensorfold_bench.py --recall-only` on a fresh server in each mode to compare recall.

In a single passphrase test, learned selection returned the correct answer at 440, 2,465 and 6,110 tokens (and at 4,524 tokens with 1M × 8 slots). The recent-window mode returned the correct answer at 440, a wrong answer at 2,465 and no final answer within 96 generated tokens at 6,110. At 6,110 tokens, server prefill took 4.53 seconds with learned selection and 2.53 seconds with the recent window. This small test does not establish full 1M recall or parity with vLLM.

### Rebuild and benchmark

The native build pins [TensorFold 152b6032](https://github.com/davidkinnes/TensorFold/commit/152b6032a873569beff4ec23c98a9cece6e025c4). It applies patches 0002 and 0003 to both variants and patch 0004 only to NVFP4 in a temporary directory. Each checkpoint has a separate binary and CUDA module. `TENSORFOLD_REF` can override the revision. Use `MODEL_VARIANT=original TENSORFOLD_GB10_PATCH=0` for the historical unpatched build.

Start with the server stopped and the GPU idle. The optional checks compare learned selection and FP4 kernels against reference outputs. The benchmark rejects concurrent traffic and unexpected cold prefix hits.

```bash
python3 scripts/test_profiles.py
for variant in original nvfp4; do
  export MODEL_VARIANT="$variant"
  TENSORFOLD_CHECK_FP4=1 TENSORFOLD_CHECK_DSA=1 ./scripts/prepare-tensorfold.sh
  ./start.sh
  python3 scripts/tensorfold_bench.py --check-edits --six-streams > "$variant.jsonl"
  python3 scripts/tensorfold_bench.py --recall-only > "$variant-recall.jsonl"
  python3 scripts/check_tensorfold_tools.py
  ./stop.sh
done
unset MODEL_VARIANT
```

To reproduce the backend comparison, run this against either backend:

```bash
python3 scripts/parity_bench.py --url http://127.0.0.1:8888/v1 --top-p 1.0  # reproduce historical table
python3 scripts/parity_bench.py --url http://127.0.0.1:8888/v1 --skip-prefill  # current defaults
```

---

## Quick Start

### Prerequisites

- **Hardware:** 1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)
- **TensorFold** requires Git, Python 3, the CUDA 13.0+ toolkit with `nvcc` and Zig 0.17.0. The preparation script downloads Zig if needed. Install the Hugging Face CLI (`hf`) or Python package `huggingface_hub` to download missing weights.
- **vLLM** requires Git, Python 3, Docker with NVIDIA Container Toolkit and an NVIDIA 580.x or newer driver.
- **Storage** needs about 62 GiB for the NVFP4 checkpoint or 59 GiB for the original. Allow about 121 GiB for both sets of weights plus space for build caches and optional Docker images.

### 1. Clone & Start

```bash
git clone https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark.git
cd NemoChonk-Nano-95B-DGX-Spark
cp .env.sample .env   # optional: customize PORT, CONTEXT, MODEL_DIR, API_KEY
./start.sh
```

On first launch the recipe compiles the selected engine and downloads its checkpoint. Use `MODELS_DIR` for the shared parent directory. Each variant has its own subdirectory, `NemoChonk-Nano-95B-A7B-Preview-NVFP4` or `NemoChonk-Nano-95B-A7B-Preview`. An explicit `MODEL_DIR` must match the selected checkpoint. Clear any old `MODEL_DIR`, `IMAGE`, `MOE_BACKEND` and `MTP_TOKENS` overrides when switching to the new defaults.

To prepare without launching, run `./scripts/prepare-tensorfold.sh` or `./scripts/prepare.sh` for the optional vLLM image. Pass `--skip-download` to build only.

### 2. Stop, Restart & Status

```bash
./start.sh status     # container state + /v1/models
./start.sh restart    # graceful stop + fresh start
./stop.sh             # graceful stop (unlinks /dev/shm cleanly)
```

### 3. Query the Server

Use **`top_p=0.95`** for coding, structured output, tool calls and multi-step reasoning. This is TensorFold’s default. Send it explicitly to vLLM.

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 0.95,
    "min_p": 0.005
  }'
```

A shorter decode-only benchmark:

```bash
python3 scripts/bench.py --url http://127.0.0.1:8888/v1 --streams 1,2,4
```

#### Native function calls

On TensorFold, send OpenAI-style `tools` to `/v1/chat/completions` with `tool_choice` set to `auto` or `none`. Required and named choices return HTTP 400. When the model requests a function, the server returns `finish_reason: "tool_calls"` and the function name, call ID and JSON arguments. Streaming clients receive tool deltas once the complete set of calls has been validated.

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

## Original MXFP4 vLLM configuration

The following settings apply to `BACKEND=vllm MODEL_VARIANT=original` on the GB10.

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
- **1M context (`CONTEXT=1048576`, 6 slots):** Default for both backends on a dedicated 123 GiB Spark. Lower `CONTEXT=524288` or `SLOTS=4` if you need more UMA headroom.
- **Port exposure.** The native TensorFold server binds to all interfaces and does not enforce `API_KEY`. Restrict access with a firewall or an authenticated reverse proxy. The `HOST` and `API_KEY` serving options apply to vLLM.

---

## Credits

- **Model & vLLM fork:** [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) & NVIDIA Nemotron Coalition ([`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview))
- **NVFP4 checkpoint and optional vLLM patches** by [sojufx](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark). The [model license](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4/blob/main/LICENSE.md) applies to the weights.
- **Inference & kernels:** [vLLM](https://github.com/vllm-project/vllm), FlashInfer, Humming kernels
- **Recipe structure & DGX Spark inspiration:** [Mia's AI Lab](https://mia-ai.net/)
