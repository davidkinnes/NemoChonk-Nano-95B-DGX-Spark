#!/usr/bin/env bash
# Shared settings for start.sh, stop.sh, and the prepare scripts.
# Precedence: environment > ./.env > defaults below.
if [[ -f ./.env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < ./.env
fi
unset _line _key _value

# Storage
MODELS_DIR="${MODELS_DIR:-$HOME/.cache/nemochonk/models}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/nemochonk/cache}"
STATE_DIR="${STATE_DIR:-./.state}"

# Engine: spark.cu (bare-metal C++17 / CUDA 13, built from source)
SPARKCU_REPO="${SPARKCU_REPO:-https://github.com/andginja/spark.cu.git}"
SPARKCU_REF="${SPARKCU_REF:-v12.0.1}"
SPARKCU_SRC_DIR="${SPARKCU_SRC_DIR:-$CACHE_DIR/spark.cu-src}"
SPARKCU_BIN="${SPARKCU_SRC_DIR}/build/spark-cu"
SPARKCU_PID_FILE="${SPARKCU_PID_FILE:-$STATE_DIR/spark-cu.pid}"
SPARKCU_LOG_FILE="${SPARKCU_LOG_FILE:-$STATE_DIR/spark-cu.log}"

# Weights (stock checkpoint; both drafters are the v11-crown zero-extra-quant setup)
MODEL_ID="${MODEL_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/NemoChonk-Nano-95B-A7B-Preview}"
DFLASH_REPO="${DFLASH_REPO:-andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12}"
DFLASH_DIR="${DFLASH_DIR:-$MODELS_DIR/NemoChonk-Nano-95B-A7B-DFlash2-v12}"
EAGLE3_REPO="${EAGLE3_REPO:-andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap}"
EAGLE3_FILE="${EAGLE3_FILE:-$MODELS_DIR/eagle3_v10_crown.safetensors}"

# Serving defaults (DGX Spark GB10 sm_121a, 128 GB unified memory)
SPARK_PROFILE="${SPARK_PROFILE:-v11-crown}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
SPARK_MAX_SEQ="${SPARK_MAX_SEQ:-1048576}"
SPARK_KV_TOKENS="${SPARK_KV_TOKENS:-2097152}"
SPARK_MAX_BATCH="${SPARK_MAX_BATCH:-8}"
SPARK_BATCH_MTP="${SPARK_BATCH_MTP:-8}"
SPARK_DFLASH_BLOCK="${SPARK_DFLASH_BLOCK:-16}"
# 1 = keep the global suffix automaton (default serving); 0 = strict isolated benchmarking.
SPARK_NO_GLOBAL_SAM="${SPARK_NO_GLOBAL_SAM:-0}"
# 1 = drop page cache before launch for full KV headroom (UMA).
DROP_CACHES="${DROP_CACHES:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-900}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"

NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
# GB10 = sm_121a; RTX 50 / RTX PRO 6000 Blackwell = sm_120a.
SPARKCU_ARCH="${SPARKCU_ARCH:-sm_121a}"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }
