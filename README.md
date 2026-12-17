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

1. **`BACKEND=tensorfold` (default, fastest on GB10):** Native Zig + `sm_121` CUDA engine ([`davidkinnes/TensorFold`](https://github.com/davidkinnes/TensorFold/tree/feat/mistral5)) with load-time FP8 linear quantization, fused register-resident GDP chain, fused LM-head argmax, adaptive **MTP-3 + batched `M=B` CUDA Graphs**, FP8 KV cache (**512K × 8 slots in ~76 GiB total RAM**), **~20 s cold start**, and SparkDash-compatible `/health` + `/metrics`.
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

Measured on **1× NVIDIA DGX Spark (GB10 `sm_121`, BIOS `5.36_0ACUM028`, driver `580.178.04`, CUDA `13.0`, `123 GiB` usable RAM)** — `524,288` context × `8` slots, 256 completion tokens per stream (streaming SSE):

### Decode Throughput — Code (`tensorfold` vs. `vllm`)

| Concurrency | TensorFold (Adaptive MTP-3 + M=B) | TensorFold Avg TTFT | vLLM (MTP-3 + Humming) | vLLM Avg TTFT | Speedup |
|---:|---:|---:|---:|---:|---:|
| **×1** | **30.7 tok/s** (`29.7` agg) | **328 ms** | 19.0 tok/s | 1,020 ms | **+62% faster, 3.1× lower TTFT** |
| **×2** | **45.8 tok/s** (`24.0`/stream) | **553 ms** | 32.6 tok/s | 794 ms | **+40% faster** |
| **×4** | **72.0 tok/s** (`19.4`/stream) | **1,071 ms** | 57.1 tok/s | 1,536 ms | **+26% faster** |

### Decode Throughput — Prose (`tensorfold` vs. `vllm`)

| Concurrency | TensorFold (Adaptive MTP-3 + M=B) | TensorFold Avg TTFT | vLLM (MTP-3 + Humming) | vLLM Avg TTFT | Speedup |
|---:|---:|---:|---:|---:|---:|
| **×1** | **26.6 tok/s** (`25.9` agg) | **297 ms** | 16.8 tok/s | 592 ms | **+58% faster, 2.0× lower TTFT** |
| **×2** | **46.6 tok/s** (`24.2`/stream) | **451 ms** | 29.7 tok/s | 801 ms | **+57% faster, 1.8× lower TTFT** |
| **×4** | **73.0 tok/s** (`19.4`/stream) | **872 ms** | 52.9 tok/s | 1,199 ms | **+38% faster, 1.4× lower TTFT** |

### Startup & Footprint (`524,288` Context × `8` Slots)

| Metric | TensorFold (`BACKEND=tensorfold`) | vLLM (`BACKEND=vllm`) |
|---|---:|---:|
| **Cold startup** | **~20 s** | ~3 min (first boot ~5–6 min) |
| **System RAM used** | **76 GiB** (`46 GiB` free) | 108 GiB (`13 GiB` free) |
| **SparkDash telemetry** | `/v1/models` (`owned_by: tensorfold`), `/health`, `/metrics` | `/v1/models`, `/metrics` |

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

Reproduce the benchmark table above:

```bash
python3 scripts/bench.py --url http://127.0.0.1:8888/v1 --streams 1,2,4
```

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
