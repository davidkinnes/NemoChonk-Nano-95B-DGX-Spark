#!/usr/bin/env bash
# Build the native TensorFold Mistral 5 CUDA backend (sm_121) for NVIDIA DGX Spark.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export BACKEND=tensorfold
source ./scripts/config.sh

TF_REPO="${TENSORFOLD_REPO:-https://github.com/davidkinnes/TensorFold.git}"
TF_DIR="${TENSORFOLD_DIR:-$CACHE_DIR/tensorfold-src}"
TF_BIN_DIR="$TENSORFOLD_BIN_DIR"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ZIG="${ZIG:-$(command -v zig || echo /opt/zig/zig)}"

if [[ "$MODEL_VARIANT" == nvfp4 && "${TENSORFOLD_GB10_PATCH:-1}" != 1 ]]; then
  die "NVFP4 requires TENSORFOLD_GB10_PATCH=1"
fi
[[ -x "$NVCC" ]] || die "nvcc not found at $NVCC (install CUDA 13.0+ toolkit)"

if [[ ! -x "$ZIG" ]]; then
  log "Installing Zig 0.17.0 (aarch64-linux) into $CACHE_DIR/zig"
  mkdir -p "$CACHE_DIR/zig"
  curl -fsSL "https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz" \
    | tar -xJ --strip-components=1 -C "$CACHE_DIR/zig"
  ZIG="$CACHE_DIR/zig/zig"
fi

# Keep both variants on the same revision without touching a working checkout.
if [[ ! -d "$TF_DIR/.git" ]]; then
  git init -q "$TF_DIR"
fi
if [[ ! "$TENSORFOLD_REF" =~ ^[0-9a-f]{40}$ ]] || ! git -C "$TF_DIR" cat-file -e "$TENSORFOLD_REF^{commit}" 2>/dev/null; then
  git -C "$TF_DIR" fetch --depth 1 "$TF_REPO" "$TENSORFOLD_REF"
  revision="$(git -C "$TF_DIR" rev-parse FETCH_HEAD)"
else
  revision="$TENSORFOLD_REF"
fi
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
git -C "$TF_DIR" archive "$revision" zig/src/families/mistral5 zig/src/core/tokenizer \
  'zig/kernels/cuda/mistral5*' | tar -x -C "$stage"
TF_DIR="$stage"

if [[ "${TENSORFOLD_GB10_PATCH:-1}" == 1 ]]; then
  log "Applying GB10 optimizations to TensorFold $revision"
  (cd "$stage" && git apply -) < patches/0002-tensorfold-gb10.patch
  (cd "$stage" && git apply -) < patches/0003-tensorfold-prefill.patch
  (cd "$stage" && git apply -) < patches/0005-tensorfold-dsa-tc.patch
  if [[ "$MODEL_VARIANT" == nvfp4 ]]; then
    log "Applying NVFP4 expert support and native SM121a FP4 Tensor Core prefill"
    (cd "$stage" && git apply -) < patches/0004-tensorfold-nvfp4.patch
    (cd "$stage" && git apply -) < patches/0006-tensorfold-nvfp4-tc.patch
  fi
  if [[ "${TENSORFOLD_CHECK_DSA:-0}" == 1 ]]; then
    "$NVCC" -arch=sm_121 -O3 -I"$TF_DIR/zig/kernels/cuda" scripts/check_tensorfold_index.cu -o "$stage/check-index"
    "$stage/check-index"
  fi
  if [[ "${TENSORFOLD_CHECK_FP4:-0}" == 1 ]]; then
    "$NVCC" -arch=sm_121 -O3 -I"$TF_DIR/zig/kernels/cuda" scripts/check_tensorfold_fp4.cu -o "$stage/check-fp4"
    "$stage/check-fp4"
    if [[ "$MODEL_VARIANT" == nvfp4 ]]; then
      "$NVCC" -arch=sm_121 -O3 -I"$TF_DIR/zig/kernels/cuda" scripts/check_tensorfold_nvfp4.cu -o "$stage/check-nvfp4"
      "$stage/check-nvfp4"
    fi
  fi
fi

mkdir -p "$TF_BIN_DIR"
NVCC_ARCH=(-arch=sm_121)
if [[ "$MODEL_VARIANT" == nvfp4 && "${TENSORFOLD_GB10_PATCH:-1}" == 1 ]]; then
  NVCC_ARCH=(-gencode=arch=compute_121a,code=sm_121a)
fi
log "Compiling Mistral 5 sm_121 CUDA kernels (mistral5_ops.cubin)"
"$NVCC" "${NVCC_ARCH[@]}" --cubin -O3 \
  "$TF_DIR/zig/kernels/cuda/mistral5_ops.cu" \
  -o "$stage/mistral5_ops.cubin"

log "Compiling tensorfold-mistral5 (Zig ReleaseFast)"
(
  cd "$TF_DIR"
  "$ZIG" build-exe -O ReleaseFast -lc \
    --dep tekken \
    -Mroot=zig/src/families/mistral5/server.zig \
    -Mtekken=zig/src/core/tokenizer/tekken.zig \
    -femit-bin="$stage/tensorfold-mistral5"
)
mv "$stage/mistral5_ops.cubin" "$stage/tensorfold-mistral5" "$TF_BIN_DIR/"
printf '%s\n' "$TENSORFOLD_BUILD" > "$TF_BIN_DIR/build-profile"

if [[ "${1:-}" != --skip-download ]]; then
  ./scripts/prepare-weights.sh
fi

log "TensorFold Mistral 5 ready: $TF_BIN_DIR/tensorfold-mistral5"
