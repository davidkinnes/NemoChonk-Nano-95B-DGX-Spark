<h1 align="center">Mistral 5 Nano (NemoChonk 95B-A7B) on one DGX Spark — spark.cu</h1>

<p align="center">
  <img src="assets/banner-gb10-68afafdd.svg" alt="Mistral 5 Nano (NemoChonk 95B-A7B) on one NVIDIA DGX Spark (GB10)." width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Engine-spark.cu_v12.0.1_(v12-crown)-76B900.svg" alt="spark.cu v12.0.1 v12-crown" />
  <img src="https://img.shields.io/badge/CUDA-13.0_%7C_DGX_Spark_(sm__121a)-76B900.svg" alt="CUDA 13.0 DGX Spark sm_121a" />
</p>

Run [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one NVIDIA DGX Spark with **[spark.cu](https://github.com/andginja/spark.cu)** — a bare-metal C++17 / CUDA 13 inference engine (no Python, no PyTorch, no Docker, no vLLM) built for the GB10's unified LPDDR5X bus and Blackwell `sm_121a` Tensor Cores. The default is the **`v12-crown`** preset: native MXFP4 with zero extra quant files, hybrid **DFlash2 + 3-Tap EAGLE-3** speculative decoding, 1,048,576 tokens of context and a 2M-token FP8 KV pool. It serves the model ID `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

This recipe pins **spark.cu v12.0.1**, the revision deployed on spark2.dns.business.

[Quick start](#quick-start) · [Query the server](#3-query-the-server) · [Telemetry](#4-live-telemetry) · [Configuration](#configuration) · [Systemd service](#run-as-a-systemd-service)

## Quick Start

### Prerequisites

- **Hardware:** 1× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified memory). For RTX 50 / RTX PRO 6000 Blackwell (`sm_120a`) set `SPARKCU_ARCH=sm_120a`.
- **Toolchain:** Git, the CUDA 13.0+ toolkit with `nvcc` (default `/usr/local/cuda/bin/nvcc`), and `g++`. No Python packages are needed to build or run the engine.
- **Weights:** the Hugging Face CLI (`hf`) or the Python package `huggingface_hub` to download the checkpoint and drafters (~60 GiB total).
- **Storage:** about 62 GiB for the stock checkpoint plus ~1.3 GiB for the two drafters.

### 1. Clone & Start

```bash
git clone https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark.git
cd NemoChonk-Nano-95B-DGX-Spark
cp .env.sample .env   # optional: customize PORT, SPARKCU_REF, SPARKCU_ARCH, paths
./start.sh
```

On first launch the recipe clones spark.cu at the pinned revision, compiles `build/spark-cu` (a few minutes), downloads the checkpoint and drafters, then starts the server and waits for `/health`. Subsequent runs reuse the checkout and weights and only rebuild when `SPARKCU_REF` changes.

### 2. Stop, Restart & Status

```bash
./start.sh status     # server state + /v1/models
./start.sh restart    # graceful stop + fresh start
./stop.sh             # graceful stop
./stop.sh --force     # immediate kill
```

### 3. Query the Server

Use **`top_p=0.95`** for coding, structured output, tool calls and multi-step reasoning.

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 0.95,
    "min_p": 0.005
  }'
```

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (Anthropic-style), `/v1/models`, `/tokenize`, `/health`, `/metrics`. `reasoning_content` is returned alongside `content` for thinking models.

A shorter decode-only benchmark:

```bash
python3 scripts/bench.py --url http://127.0.0.1:8888/v1 --streams 1,2,4
```

### 4. Live Telemetry

| Endpoint | What it reports |
|---|---|
| `GET /health` | `{"status":"ok","ready":true,"model":…}` once the model is loaded |
| `GET /v1/models` | served model ID and `max_model_len` |
| `GET /metrics` | Prometheus text: `spark_cu_*` engine metrics plus unlabelled `vllm:*` aliases (TTFT, prefill/decode E2E histograms, token counters, MTP acceptance, KV-pool and prefix-cache gauges) |
| `GET /tokenize` | token counts for a prompt |

```bash
curl -s http://127.0.0.1:8888/health
# {"status":"ok","ready":true,"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview"}

curl -s http://127.0.0.1:8888/metrics | grep -E 'spark_cu_(decode|prefill)_tokens_per_second|mtp_acceptance_rate'
```

## Configuration

Everything comes from `.env` (see `.env.sample`); exported shell variables take precedence.

| Key | Default | Meaning |
|---|---|---|
| `SPARKCU_REF` | `v12.0.1` | Engine revision: git tag, branch or commit sha |
| `SPARKCU_ARCH` | `sm_121a` | CUDA arch: `sm_121a` (GB10) or `sm_120a` (RTX 50 / RTX PRO 6000) |
| `SPARK_PROFILE` | `v12-crown` | Preset: `v12-crown` \| `v12-lossless` \| `v12-turbo` (legacy `v11-*`/`v10-*` also work) |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | Bind address |
| `SERVED_NAME` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Model ID reported by the API |
| `SPARK_MAX_SEQ` / `SPARK_KV_TOKENS` | `1048576` / `2097152` | 1M max sequence length; 2M-token FP8 KV pool (~11.6 GiB). Runtime flags — no rebuild for longer contexts |
| `SPARK_MAX_BATCH` / `SPARK_BATCH_MTP` | `8` / `8` | CUDA-graph batch size and batched MTP width |
| `SPARK_DFLASH_BLOCK` | `16` | DFlash2 block size |
| `SPARK_NO_GLOBAL_SAM` | `0` | `1` disables the cross-request suffix automaton (strict isolated benchmarking) |
| `MODEL_DIR` / `DFLASH_DIR` / `EAGLE3_FILE` | under `MODELS_DIR` | Checkpoint and drafter paths |
| `DROP_CACHES` | `1` | Flush the Linux page cache before launch (UMA headroom) |

### Drafters and fine-tunes

`v12-crown` runs the stock checkpoint with two drafters the engine morphs between token-by-token (with exact target verification): the **DFlash2** block-diffusion drafter (1.1 GiB) and the **3-Tap EAGLE-3** drafter (209 MB). DFlash2 was distilled on the stock checkpoint's hidden states: when serving a fine-tune (e.g. a derisked/uncensored variant), clear `DFLASH_DIR` in `.env` so the engine falls back to EAGLE-3 + SAM. `v12-turbo` additionally needs `FITQ_EORA_FILE` (1.15 GiB patch).

## Run as a systemd service

The spark2.dns.business deployment runs the engine directly under systemd instead of `start.sh`. Equivalent unit (`/etc/systemd/system/spark-cu.service`):

```ini
[Unit]
Description=spark.cu Mistral 5 Nano inference server
After=network-online.target nvidia-persistenced.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/spark.cu
Environment=LD_LIBRARY_PATH=/usr/local/cuda/lib64
ExecStart=/opt/spark.cu/scripts/launch.sh
Restart=on-failure
RestartSec=10
TimeoutStartSec=infinity
TimeoutStopSec=120
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

`launch.sh` with no arguments reads the engine repo's `.env` (profile, port, model paths, batch/context flags), so keep the serving settings there rather than in CLI arguments. Adjust `WorkingDirectory` and `ExecStart` to your own spark.cu checkout (spark2.dns.business keeps it at `/opt/spark.cu`).

## Performance

spark.cu benchmark numbers for this recipe will be added here once measured on the spark2 deployment. The previous engine's (TensorFold / vLLM) benchmark data remains in this repo's git history.

## Credits

- **Engine:** [spark.cu](https://github.com/andginja/spark.cu) by andginja and contributors — bare-metal C++17 / CUDA 13 inference for the DGX Spark GB10.
- **Model:** [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) & NVIDIA Nemotron Coalition; v12 drafters by [andginja](https://huggingface.co/andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12) (DFlash2) and [andginja](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap) (3-Tap EAGLE-3).
- **Recipe structure & DGX Spark inspiration:** [Mia's AI Lab](https://mia-ai.net/).
