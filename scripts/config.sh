#!/usr/bin/env bash
# Shared settings for start.sh, stop.sh, and scripts/prepare.sh.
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

# Model & container
MODEL_ID="${MODEL_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
SERVED_NAME="${SERVED_NAME:-NemoChonk-Nano-95B-A7B-Preview}"
IMAGE="${IMAGE:-nemochonk-nano-spark:preview}"
CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-nano}"

# Pinned upstream Mistral vLLM fork commit + precompiled aarch64 wheel commit
MISTRAL_VLLM_REPO="${MISTRAL_VLLM_REPO:-https://github.com/mistral/Mistral5-NemoChonk-Preview.git}"
MISTRAL_VLLM_COMMIT="${MISTRAL_VLLM_COMMIT:-16916ca8d880553d3fa46e40715654c1b6d2f2c3}"
VLLM_PRECOMPILED_COMMIT="${VLLM_PRECOMPILED_COMMIT:-5443de9e975463966b139b7d0432f074b3f0cfc2}"

# Storage
MODELS_DIR="${MODELS_DIR:-$HOME/.cache/nemochonk/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/NemoChonk-Nano-95B-A7B-Preview}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/nemochonk/cache}"
STATE_DIR="${STATE_DIR:-./.state}"

# Network
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
API_KEY="${API_KEY:-}"

# Backend: "tensorfold" (native Zig + CUDA) or "vllm" (Docker). See README.md for GB10 benchmarks.
BACKEND="${BACKEND:-tensorfold}"
TENSORFOLD_REPO="${TENSORFOLD_REPO:-https://github.com/davidkinnes/TensorFold.git}"
TENSORFOLD_BRANCH="${TENSORFOLD_BRANCH:-feat/mistral5}"
TENSORFOLD_BIN_DIR="${TENSORFOLD_BIN_DIR:-$CACHE_DIR/tensorfold-bin}"
TENSORFOLD_PID_FILE="${TENSORFOLD_PID_FILE:-$STATE_DIR/tensorfold-mistral5.pid}"
TENSORFOLD_LOG_FILE="${TENSORFOLD_LOG_FILE:-$STATE_DIR/tensorfold-mistral5.log}"
export TENSORFOLD_LEARNED_DSA="${TENSORFOLD_LEARNED_DSA:-1}"

# Serving defaults (DGX Spark GB10 sm_121)
CONTEXT="${CONTEXT:-1048576}"
SLOTS="${SLOTS:-8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MOE_BACKEND="${MOE_BACKEND:-humming}"
MTP_TOKENS="${MTP_TOKENS:-3}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"
DROP_CACHES="${DROP_CACHES:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-900}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }
