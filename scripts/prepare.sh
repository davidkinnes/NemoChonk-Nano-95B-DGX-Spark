#!/usr/bin/env bash
# Prepare the DGX Spark image and download Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) weights.
# Usage: ./scripts/prepare.sh [--rebuild] [--skip-download]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
SKIP_DOWNLOAD=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --skip-download) SKIP_DOWNLOAD=1 ;;
    -h|--help) echo "Usage: $0 [--rebuild] [--skip-download]"; exit 0 ;;
    *) die "Unknown argument: $arg" ;;
  esac
done

log "Preflight checks"
command -v docker >/dev/null || die "docker is not installed"
arch="$(uname -m)"
[[ "$arch" == "aarch64" ]] || warn "Expected aarch64 (DGX Spark), found $arch"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || die "nvidia-smi failed"

mkdir -p "$MODELS_DIR" "$CACHE_DIR" "$STATE_DIR"

if (( REBUILD )) || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  log "Building Docker image $IMAGE (ARM64 + precompiled vLLM + SM12x MXFP4 patch)"
  docker build \
    --build-arg "MISTRAL_VLLM_REPO=$MISTRAL_VLLM_REPO" \
    --build-arg "MISTRAL_VLLM_COMMIT=$MISTRAL_VLLM_COMMIT" \
    --build-arg "VLLM_PRECOMPILED_COMMIT=$VLLM_PRECOMPILED_COMMIT" \
    -f docker/Dockerfile \
    -t "$IMAGE" \
    .
else
  log "Image $IMAGE already present (pass --rebuild to rebuild)"
fi

if (( ! SKIP_DOWNLOAD )); then
  if [[ -f "$MODEL_DIR/params.json" && -f "$MODEL_DIR/tekken.json" && -f "$MODEL_DIR/consolidated.safetensors.index.json" ]]; then
    log "Weights already present in $MODEL_DIR"
  else
    log "Downloading $MODEL_ID (~58 GiB) into $MODEL_DIR"
    mkdir -p "$MODEL_DIR"
    docker run --rm \
      -e HF_HUB_DISABLE_XET=1 \
      ${HF_TOKEN:+-e "HF_TOKEN=$HF_TOKEN"} \
      -v "$MODEL_DIR:/target" \
      --entrypoint python3 \
      "$IMAGE" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL_ID', local_dir='/target', max_workers=4))
"
  fi
fi

log "Ready. Start the server with: ./start.sh"
