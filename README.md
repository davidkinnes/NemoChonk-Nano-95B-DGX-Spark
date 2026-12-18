<h1 align="center">Mistral 5 Nano (NemoChonk 95B-A7B) on one DGX Spark</h1>

<p align="center">
  <img src="assets/banner.jpg" alt="Mistral 5 Nano (NemoChonk 95B-A7B) on 1x NVIDIA DGX Spark" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/CUDA-13.0_%7C_DGX_Spark_(sm__121)-76B900.svg" alt="CUDA 13.0 DGX Spark sm_121" />
  <img src="https://img.shields.io/badge/Context-512K_x_8_Slots_(FP8_KV)-orange.svg" alt="Context 512K x 8 Slots" />
  <img src="https://img.shields.io/badge/Weights-MXFP4_MoE_%2B_MTP3-FFAF00.svg" alt="MXFP4 MoE + MTP3" />
</p>

Self-contained recipe for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano Preview: 95.2B total / 6.7B active MoE, native MXFP4, 3-token MTP, 512K × 8 slots default / 1M max) on a **single NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory)** with your choice of two backends:

1. **`BACKEND=tensorfold` (default; fastest decode at ×1–×4, cold start and follow-up turns — see [Prefill](#prefill-prompt-processing)):** Native Zig + `sm_121` CUDA engine ([`davidkinnes/TensorFold`](https://github.com/davidkinnes/TensorFold/tree/feat/mistral5)) with load-time FP8 linear quantization, fused register-resident GDP chain, fused LM-head argmax, adaptive **MTP-3 + batched `M=B` CUDA Graphs** (greedy and sampled), batched tensor-core prefill with a prompt prefix cache, FP8 KV cache (**512K × 8 slots in ~78 GiB total RAM**), **~20 s cold start**, and upstream-TensorFold-shaped `/health`, `/v1/load` and `/metrics` telemetry (live decode and prefill tok/s).
2. **`BACKEND=vllm`:** Mistral's official vLLM fork with our 1-line `sm_121` Humming MXFP4 patch (Docker, tool calling, `/v1/responses`).

> Inspired by [Mia's AI Lab](https://mia-ai.net/) DGX Spark recipes.

---

## Highlights

- **Single DGX Spark (`TP=1`, 512K × 8 slots):** Default `CONTEXT=524288` and `SLOTS=8` (`--max-num-seqs 8`), fitting in `55.62 GiB` weights + `44.65 GiB` FP8 KV cache (`fp8_ds_mla`) + `~4 GiB` CUDA graphs, leaving `~13 GiB` host headroom on a 123 GiB Spark with Display Reserved Memory set to `Auto`.
- **Optional Native TensorFold Backend (`davidkinnes/TensorFold`, branch `feat/mistral5`):** Zero-Python Zig + native `sm_121` CUDA engine with load-time FP8 linear quantization, native packed MXFP4 MoE, FP8 KV cache (**512K × 8 slots in ~71 GiB total RAM**), and full 44-layer CUDA Graph capture — **`27.0 tok/s` single-stream decode** (without MTP) and **~11 s cold startup**.
- **No 20-minute CUDA compile**: Uses vLLM's official `aarch64` precompiled wheel (`VLLM_USE_PRECOMPILED=1`, pinned to commit `5443de9e975463966b139b7d0432f074b3f0cfc2`) on `nvidia/cuda:13.0.2-devel-ubuntu24.04`.
- **Day-0 `sm_121` (GB10) support**: Applies a minimal 1-line patch ([`patches/0001-sm12x-mxfp4-routed-experts.patch`](patches/0001-sm12x-mxfp4-routed-experts.patch)) so GB10 (`family 120`) dispatches MXFP4 routed experts to **Humming (`HummingIndexedExperts`)** instead of falling through to the `SM100`-only FlashInfer CuTe-DSL kernel, while dense linears run on `FlashInferCutlassMxfp8LinearKernel` (`sm120`).
- **Built-in 3-token MTP + CUDA Graphs**: Captures 51/51 piecewise CUDA graphs, with native Mistral reasoning (`reasoning_effort`: `low` / `high` / `max`) and tool calling (`/v1/chat/completions` and `/v1/responses`).

---

## Measured Performance

Measured on **1× NVIDIA DGX Spark (GB10 `sm_121`, BIOS `5.36_0ACUM028`, driver `580.178.04`, CUDA `13.0`, `123 GiB` usable RAM)** — `524,288` context × `8` slots, 256 completion tokens per stream (streaming SSE), with `scripts/parity_bench.py`. TensorFold is [`davidkinnes/TensorFold@feat/mistral5`](https://github.com/davidkinnes/TensorFold/tree/feat/mistral5), the build `./start.sh` compiles; its greedy output matches the vLLM reference token for token single-stream.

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
- **Software:** Docker with NVIDIA Container Toolkit (`docker --gpus all`), NVIDIA driver `580.x+` (CUDA 13.0+)
- **Disk:** ~90 GB free (~58 GiB for model weights + ~25 GiB for the Docker image and FlashInfer JIT cache)

### 1. Clone & Start

```bash
git clone https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark.git
cd NemoChonk-Nano-95B-DGX-Spark
cp .env.sample .env   # optional: customize PORT, CONTEXT, MODEL_DIR, API_KEY
./start.sh
```

On the first run, `./start.sh` automatically runs `./scripts/prepare.sh` to:
1. Build `nemochonk-nano-spark:preview` (clones `mistral/Mistral5-NemoChonk-Preview` at commit `16916ca8`, applies the `SM12x` patch, installs precompiled `aarch64` vLLM + `runai-model-streamer`).
2. Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` (~58 GiB, ungated) — or set `MODEL_DIR=/path/to/mistral-5-nano-mxfp4` in `.env` if you already downloaded the torrent weights.
3. Flush Linux page cache (`DROP_CACHES=1`), start the container (`--restart unless-stopped`), wait for `/health`, and run a smoke test.

First boot takes ~5–6 minutes while FlashInfer JIT-compiles `mxfp8_gemm_cutlass_sm120` and `sampling` (cached in `CACHE_DIR`); subsequent boots take ~3 minutes.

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
- **Port exposure:** `HOST=0.0.0.0` binds all interfaces by default; set `API_KEY=...` or `HOST=127.0.0.1` in `.env` if your Spark is on an untrusted network.

---

## Credits

- **Model & vLLM fork:** [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) & NVIDIA Nemotron Coalition ([`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview))
- **Inference & kernels:** [vLLM](https://github.com/vllm-project/vllm), FlashInfer, Humming kernels
- **Recipe structure & DGX Spark inspiration:** [Mia's AI Lab](https://mia-ai.net/)
