<h1 align="center">Mistral 5 Nano (NemoChonk 95B-A7B) on one DGX Spark</h1>

<p align="center">
  <img src="assets/banner-gb10-ee26f74a.jpg" alt="Mistral 5 Nano on one DGX Spark. TensorFold achieved 41.74 tok/s for greedy code, 96.33 tok/s across four streams, 2,385 tok/s cold prefill and 85 ms to first token on a repeated prompt." width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/CUDA-13.0_%7C_DGX_Spark_(sm__121)-76B900.svg" alt="CUDA 13.0 DGX Spark sm_121" />
  <img src="https://img.shields.io/badge/Context-512K_x_8_Slots_(FP8_KV)-orange.svg" alt="Context 512K x 8 Slots" />
  <img src="https://img.shields.io/badge/Weights-MXFP4_MoE_%2B_MTP3-FFAF00.svg" alt="MXFP4 MoE + MTP3" />
</p>

Serve [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one NVIDIA DGX Spark (GB10, `sm_121`). The model has 95.2B parameters, with 6.7B active per token. Both backends use native MXFP4 experts, three-token speculative decoding and a default context of 524,288 tokens across eight slots.

- **TensorFold** is the default. The [native Zig and CUDA engine](https://github.com/davidkinnes/TensorFold/tree/feat/mistral5) starts in about 20 seconds once built and uses about 78 GiB of system RAM. Choose it for interactive generation and repeated prompts.
- **vLLM** runs Mistral's fork in Docker with a [GB10 patch for Humming](patches/0001-sm12x-mxfp4-routed-experts.patch). Choose it for tool calling, `/v1/responses` or [long first-time prompts](#prefill-prompt-processing).

[Quick start](#quick-start) · [Rebuild and benchmark](#rebuild-and-benchmark) · [Live telemetry](#4-live-telemetry-backendtensorfold)

## TensorFold performance on GB10

The banner shows the live results below. We tested the same model on one Spark before and after applying the patch to TensorFold [2b3f6355](https://github.com/davidkinnes/TensorFold/commit/2b3f6355fca961f380ed31f7d34ddc76b35cccf0), with the same context, slot count and request sequence.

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

### GB10 optimizations

The native build applies [a local patch](patches/0002-tensorfold-gb10.patch) to a temporary copy of TensorFold's
`feat/mistral5` sources. It unpacks FP4 weights with register lookups during prefill and shared memory during
decode. It skips attention and expert work when the draft model only needs to refresh its KV cache.
An exact prompt match can restore the saved final hidden state and run the output head again with the new
sampling settings. The existing snapshot threshold of 64 tokens still applies.

### Rebuild and benchmark

To reproduce, run each build on an idle GPU with the server stopped during compilation. The optional
GPU check compares all 65,536 packed FP4 byte and scale combinations five times.

```bash
TENSORFOLD_GB10_PATCH=0 ./scripts/prepare-tensorfold.sh
./start.sh
python3 scripts/tensorfold_bench.py > baseline.jsonl
./stop.sh
TENSORFOLD_GB10_PATCH=1 TENSORFOLD_CHECK_FP4=1 ./scripts/prepare-tensorfold.sh
./start.sh
python3 scripts/tensorfold_bench.py > tuned.jsonl
```

Existing installations need to rerun `scripts/prepare-tensorfold.sh` to rebuild. Set
`TENSORFOLD_GB10_PATCH=0` for an unpatched branch or if a newer checkout has incompatible changes.

## Original TensorFold and vLLM comparison

These earlier benchmarks used unpatched TensorFold and a different workload. The tables below retain the original sampled results and 256-token comparisons for both backends.

Measured on **1× NVIDIA DGX Spark (GB10 `sm_121`, BIOS `5.36_0ACUM028`, driver `580.178.04`, CUDA `13.0`, `123 GiB` usable RAM)** — `524,288` context × `8` slots, 256 completion tokens per stream (streaming SSE), with `scripts/parity_bench.py`. TensorFold is [`davidkinnes/TensorFold@feat/mistral5`](https://github.com/davidkinnes/TensorFold/tree/feat/mistral5) without the GB10 patch. The original single-stream greedy output matched the vLLM reference token for token.

### Decode Throughput — Sampled Code (`temperature=1.0`, `min_p=0.005`)

| Concurrency | TensorFold aggregate | TensorFold per stream | TensorFold TTFT | vLLM aggregate | vLLM per stream | vLLM TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| **×1** | **37.3 tok/s** | 38.3 tok/s | **204 ms** | 20.4 tok/s | 21.2 tok/s | 518 ms |
| **×2** | **56.8 tok/s** | 29.3 tok/s | **321 ms** | 40.5 tok/s | 21.6 tok/s | 659 ms |
| **×4** | **85.2 tok/s** | 22.4 tok/s | **614 ms** | 66.7 tok/s | 18.4 tok/s | 1,081 ms |

### Decode Throughput — Sampled Prose (`temperature=1.0`, `min_p=0.005`)

| Concurrency | TensorFold aggregate | TensorFold per stream | TensorFold TTFT | vLLM aggregate | vLLM per stream | vLLM TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| **×1** | **34.3 tok/s** | 35.3 tok/s | **236 ms** | 13.6 tok/s | 17.4 tok/s | 4,213 ms |
| **×2** | **57.0 tok/s** | 29.5 tok/s | **350 ms** | 33.9 tok/s | 18.0 tok/s | 668 ms |
| **×4** | **86.4 tok/s** | 22.8 tok/s | **674 ms** | 59.4 tok/s | 16.3 tok/s | 1,055 ms |

### Decode Throughput — Greedy Code (`temperature=0`)

| Concurrency | TensorFold aggregate | TensorFold per stream | TensorFold TTFT | vLLM aggregate | vLLM per stream | vLLM TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| **×1** | **39.2 tok/s** | 40.3 tok/s | **202 ms** | 23.6 tok/s | 24.6 tok/s | 446 ms |
| **×2** | **61.6 tok/s** | 31.9 tok/s | **320 ms** | 43.2 tok/s | 22.9 tok/s | 684 ms |
| **×4** | **97.6 tok/s** | 25.8 tok/s | **615 ms** | 74.0 tok/s | 21.5 tok/s | 1,040 ms |

### Prefill (Prompt Processing)

| Prompt | TensorFold prefill | TensorFold TTFT | vLLM prefill | vLLM TTFT |
|---|---:|---:|---:|---:|
| **Cold 2K** (2,361 tok) | 1,755.2 tok/s | 1.3 s | **1,774.8 tok/s** | 1.3 s |
| **Cold 8K** (9,529 tok) | 2,112.2 tok/s | 4.5 s | **2,689.1 tok/s** | **3.5 s** |
| **8K, turn 2** (9,554 tok, prefix already seen) | **35,712.8 tok/s** | **0.27 s** | 11,060.3 tok/s | 0.9 s |
| **Cold 16K** (19,105 tok) | 2,217.5 tok/s | 8.6 s | **4,084.9 tok/s** | **4.7 s** |

> **Which backend.** The TensorFold backend decodes faster at ×1–×4, starts in ~20 s, and resumes a conversation whose prefix it has already seen in a fraction of a second (prompt prefix cache). Cold prompts are processed in batched chunks at ~1.8–2.2K tok/s: level with vLLM at 2K tokens, about half its rate at 16K. For workloads dominated by very long first-time prompts, `BACKEND=vllm` is still the quicker choice.

Reproduce:

```bash
python3 scripts/parity_bench.py --url http://127.0.0.1:8888/v1          # decode ×1/×2/×4 + prefill
python3 scripts/parity_bench.py --url http://127.0.0.1:8888/v1 --skip-prefill
```

### Startup & Footprint (`524,288` Context × `8` Slots)

| Metric | TensorFold (`BACKEND=tensorfold`) | vLLM (`BACKEND=vllm`) |
|---|---:|---:|
| **Cold startup** | **~20 s** | ~3 min (first boot ~5–6 min) |
| **System RAM used** | **78 GiB** (`44 GiB` free) | 108 GiB (`13 GiB` free) |
| **Telemetry** | `/v1/models` (`owned_by: tensorfold`), `/health` (live decode + prefill tok/s), `/v1/load`, `/metrics` — see [Live Telemetry](#4-live-telemetry-backendtensorfold) | `/v1/models`, `/metrics` |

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

For the Docker backend, set `BACKEND=vllm` in `.env`. The first launch builds the patched image and caches FlashInfer kernels. Allow about 5–6 minutes for that launch and about 3 minutes for subsequent starts.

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
