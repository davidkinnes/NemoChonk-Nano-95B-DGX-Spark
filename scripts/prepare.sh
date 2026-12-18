#!/usr/bin/env bash
# Prepare the DGX Spark image and download Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) weights.
# Usage: ./scripts/prepare.sh [--rebuild] [--skip-download]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export BACKEND=vllm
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
  if [[ "$MODEL_VARIANT" == nvfp4 ]]; then
    log "Building $IMAGE with sojufx's SM121 vLLM and FlashInfer patches"
    stage="$(mktemp -d)"
    trap 'rm -rf -- "$stage"' EXIT
    checkout() {
      git init -q "$1"
      git -C "$1" fetch -q --depth 1 "$2" "$3"
      git -C "$1" checkout -q --detach "$3"
    }
    checkout "$stage" https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark.git "$NVFP4_RECIPE_COMMIT"
    checkout "$stage/engine" "$MISTRAL_VLLM_REPO" "$MISTRAL_VLLM_COMMIT"
    git -C "$stage/engine" apply "$stage/patches/nemochonk-sm121.diff"
    docker build --build-arg "WHEEL_COMMIT=$VLLM_PRECOMPILED_COMMIT" \
      -f "$stage/docker/Dockerfile" -t "$IMAGE" "$stage"
  else
    log "Building Docker image $IMAGE (ARM64 + precompiled vLLM + SM12x MXFP4 patch)"
    docker build \
      --build-arg "MISTRAL_VLLM_REPO=$MISTRAL_VLLM_REPO" \
      --build-arg "MISTRAL_VLLM_COMMIT=$MISTRAL_VLLM_COMMIT" \
      --build-arg "VLLM_PRECOMPILED_COMMIT=$VLLM_PRECOMPILED_COMMIT" \
      -f docker/Dockerfile \
      -t "$IMAGE" \
      .
  fi
else
  log "Image $IMAGE already present (pass --rebuild to rebuild)"
fi

if (( ! SKIP_DOWNLOAD )); then
  ./scripts/prepare-weights.sh
fi

log "Ready. Start the server with: BACKEND=vllm ./start.sh"
