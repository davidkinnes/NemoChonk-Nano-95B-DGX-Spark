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

# Profiles have separate images, weight directories and caches.
BACKEND="${BACKEND:-tensorfold}"
MODEL_VARIANT="${MODEL_VARIANT:-nvfp4}"
case "$BACKEND" in
  vllm|tensorfold) ;;
  *) echo "BACKEND must be vllm or tensorfold" >&2; exit 1 ;;
esac
MODEL_BASE=NemoChonk-Nano-95B-A7B-Preview
SERVED_NAME="${SERVED_NAME:-$MODEL_BASE}"
CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-nano}"
MODELS_DIR="${MODELS_DIR:-$HOME/.cache/nemochonk/models}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/nemochonk/cache}"
STATE_DIR="${STATE_DIR:-./.state}"
case "$MODEL_VARIANT" in
  nvfp4)
    NVFP4_RECIPE_COMMIT=354e904aefd3199fabe2256cf8b43ddded04148d
    MODEL_ID="${MODEL_ID:-sojufx/$MODEL_BASE-NVFP4}"
    MODEL_REVISION="${MODEL_REVISION:-5d2bd225d8166ca954b4a6f949d3394c51673505}"
    MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/$MODEL_BASE-NVFP4}"
    IMAGE="${IMAGE:-nemochonk-nano-spark:nvfp4-${NVFP4_RECIPE_COMMIT:0:7}}"
    MOE_BACKEND="${MOE_BACKEND:-flashinfer_cutlass}"
    MTP_TOKENS="${MTP_TOKENS:-1}"
    ;;
  original)
    MODEL_ID="${MODEL_ID:-mistralai/$MODEL_BASE}"
    MODEL_REVISION="${MODEL_REVISION:-9cd610c3f4de49ebdaed5ca745acee74757713d6}"
    MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/$MODEL_BASE}"
    IMAGE="${IMAGE:-nemochonk-nano-spark:preview}"
    MOE_BACKEND="${MOE_BACKEND:-humming}"
    MTP_TOKENS="${MTP_TOKENS:-3}"
    ;;
  *) echo "MODEL_VARIANT must be nvfp4 or original" >&2; exit 1 ;;
esac

# Pinned upstream Mistral vLLM fork commit + precompiled aarch64 wheel commit
MISTRAL_VLLM_REPO="${MISTRAL_VLLM_REPO:-https://github.com/mistral/Mistral5-NemoChonk-Preview.git}"
MISTRAL_VLLM_COMMIT="${MISTRAL_VLLM_COMMIT:-16916ca8d880553d3fa46e40715654c1b6d2f2c3}"
VLLM_PRECOMPILED_COMMIT="${VLLM_PRECOMPILED_COMMIT:-5443de9e975463966b139b7d0432f074b3f0cfc2}"

# Network
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
API_KEY="${API_KEY:-}"

# Native TensorFold
TENSORFOLD_REPO="${TENSORFOLD_REPO:-https://github.com/davidkinnes/TensorFold.git}"
TENSORFOLD_REF="${TENSORFOLD_REF:-${TENSORFOLD_BRANCH:-152b6032a873569beff4ec23c98a9cece6e025c4}}"
TENSORFOLD_BIN_DIR="${TENSORFOLD_BIN_DIR:-$CACHE_DIR/tensorfold-bin/$MODEL_VARIANT}"
export TENSORFOLD_BUILD="$MODEL_VARIANT:${TENSORFOLD_GB10_PATCH:-1}:$TENSORFOLD_REF:dsa-tc:nvfp4-tc"
TENSORFOLD_PID_FILE="${TENSORFOLD_PID_FILE:-$STATE_DIR/tensorfold-mistral5.pid}"
TENSORFOLD_LOG_FILE="${TENSORFOLD_LOG_FILE:-$STATE_DIR/tensorfold-mistral5.log}"
export TENSORFOLD_LEARNED_DSA="${TENSORFOLD_LEARNED_DSA:-1}"

# Serving defaults (DGX Spark GB10 sm_121)
CONTEXT="${CONTEXT:-1048576}"
SLOTS="${SLOTS:-6}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"
DROP_CACHES="${DROP_CACHES:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-900}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }
