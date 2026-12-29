#!/usr/bin/env bash
# Fetch and build the spark.cu engine (bare-metal C++17 / CUDA 13, GB10 sm_121a).
# Usage: ./scripts/prepare-sparkcu.sh [--skip-download]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

SKIP_DOWNLOAD=0
for arg in "$@"; do
  case "$arg" in
    --skip-download) SKIP_DOWNLOAD=1 ;;
    -h|--help) echo "Usage: $0 [--skip-download]"; exit 0 ;;
    *) die "Unknown argument: $arg" ;;
  esac
done

log "Preflight checks"
[[ "$(uname -m)" == "aarch64" ]] || warn "Expected aarch64 (DGX Spark), found $(uname -m)"
[[ -x "$NVCC" ]] || die "nvcc not found at $NVCC (install the CUDA 13.0+ toolkit)"
"$NVCC" --version | grep -q 'release 13' || warn "spark.cu targets CUDA 13.0; found $("$NVCC" --version | tail -1)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || die "nvidia-smi failed"

mkdir -p "$CACHE_DIR" "$MODELS_DIR" "$STATE_DIR"

# Fetch or update the engine checkout at the pinned revision.
if [[ ! -d "$SPARKCU_SRC_DIR/.git" ]]; then
  log "Cloning $SPARKCU_REPO ($SPARKCU_REF) into $SPARKCU_SRC_DIR"
  git clone "$SPARKCU_REPO" "$SPARKCU_SRC_DIR"
  git -C "$SPARKCU_SRC_DIR" fetch --tags origin
else
  log "Updating $SPARKCU_SRC_DIR"
  git -C "$SPARKCU_SRC_DIR" fetch --tags origin
fi
git -C "$SPARKCU_SRC_DIR" checkout --detach "$SPARKCU_REF"
resolved="$(git -C "$SPARKCU_SRC_DIR" rev-parse HEAD)"
log "Engine revision: $resolved"

if [[ ! -x "$SPARKCU_BIN" || "$(git -C "$SPARKCU_SRC_DIR" rev-parse HEAD)" != "$(cat "$SPARKCU_SRC_DIR/build/revision" 2>/dev/null)" ]]; then
  log "Building spark-cu (make engine ARCH=$SPARKCU_ARCH -j, this takes a few minutes)"
  make -C "$SPARKCU_SRC_DIR" engine "ARCH=$SPARKCU_ARCH" -j"$(nproc)"
  printf '%s\n' "$resolved" > "$SPARKCU_SRC_DIR/build/revision"
fi

if (( ! SKIP_DOWNLOAD )); then
  ./scripts/prepare-weights.sh
fi

log "Ready. Start the server with: ./start.sh"
