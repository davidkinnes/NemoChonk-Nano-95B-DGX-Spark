#!/usr/bin/env bash
# Build the native TensorFold Mistral 5 CUDA backend (sm_121) for NVIDIA DGX Spark.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

TF_REPO="${TENSORFOLD_REPO:-https://github.com/davidkinnes/TensorFold.git}"
TF_BRANCH="${TENSORFOLD_BRANCH:-feat/mistral5}"
TF_DIR="${TENSORFOLD_DIR:-$CACHE_DIR/tensorfold-src}"
TF_BIN_DIR="${TENSORFOLD_BIN_DIR:-$CACHE_DIR/tensorfold-bin}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ZIG="${ZIG:-$(command -v zig || echo /opt/zig/zig)}"

[[ -x "$NVCC" ]] || die "nvcc not found at $NVCC (install CUDA 13.0+ toolkit)"

if [[ ! -x "$ZIG" ]]; then
  log "Installing Zig 0.17.0 (aarch64-linux) into $CACHE_DIR/zig"
  mkdir -p "$CACHE_DIR/zig"
  curl -fsSL "https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz" \
    | tar -xJ --strip-components=1 -C "$CACHE_DIR/zig"
  ZIG="$CACHE_DIR/zig/zig"
fi

if [[ -d "$TF_DIR/.git" ]]; then
  log "Updating TensorFold ($TF_BRANCH) in $TF_DIR"
  git -C "$TF_DIR" fetch origin "$TF_BRANCH" --depth 1
  git -C "$TF_DIR" checkout -B "$TF_BRANCH" "origin/$TF_BRANCH"
else
  log "Cloning $TF_REPO ($TF_BRANCH) into $TF_DIR"
  mkdir -p "$(dirname "$TF_DIR")"
  git clone --depth 1 --branch "$TF_BRANCH" "$TF_REPO" "$TF_DIR"
fi

if [[ "${TENSORFOLD_GB10_PATCH:-1}" == 1 ]]; then
  # Patch an isolated source tree so repeated builds leave the checkout clean.
  stage="$(mktemp -d)"
  trap 'rm -rf -- "$stage"' EXIT
  git -C "$TF_DIR" archive HEAD zig/src/families/mistral5 zig/src/core/tokenizer \
    'zig/kernels/cuda/mistral5*' | tar -x -C "$stage"
  log "Applying GB10 optimizations to TensorFold $(git -C "$TF_DIR" rev-parse --short HEAD)"
  (cd "$stage" && git apply -) < patches/0002-tensorfold-gb10.patch
  (cd "$stage" && git apply -) < patches/0003-tensorfold-prefill.patch
  TF_DIR="$stage"
  if [[ "${TENSORFOLD_CHECK_DSA:-0}" == 1 ]]; then
    "$NVCC" -arch=sm_121 -O3 -I"$TF_DIR/zig/kernels/cuda" scripts/check_tensorfold_index.cu -o "$stage/check-index"
    "$stage/check-index"
  fi
  if [[ "${TENSORFOLD_CHECK_FP4:-0}" == 1 ]]; then
    "$NVCC" -arch=sm_121 -O3 -I"$TF_DIR/zig/kernels/cuda" scripts/check_tensorfold_fp4.cu -o "$stage/check-fp4"
    "$stage/check-fp4"
  fi
fi

mkdir -p "$TF_BIN_DIR"
log "Compiling Mistral 5 sm_121 CUDA kernels (mistral5_ops.cubin)"
"$NVCC" -arch=sm_121 --cubin -O3 \
  "$TF_DIR/zig/kernels/cuda/mistral5_ops.cu" \
  -o "$TF_BIN_DIR/mistral5_ops.cubin"

log "Compiling tensorfold-mistral5 (Zig ReleaseFast)"
(
  cd "$TF_DIR"
  "$ZIG" build-exe -O ReleaseFast -lc \
    --dep tekken \
    -Mroot=zig/src/families/mistral5/server.zig \
    -Mtekken=zig/src/core/tokenizer/tekken.zig \
    -femit-bin="$TF_BIN_DIR/tensorfold-mistral5"
)

if [[ ! -f "$MODEL_DIR/params.json" ]]; then
  log "Downloading $MODEL_ID into $MODEL_DIR"
  mkdir -p "$MODEL_DIR"
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL_ID', local_dir='$MODEL_DIR')"
fi

log "TensorFold Mistral 5 ready: $TF_BIN_DIR/tensorfold-mistral5"
