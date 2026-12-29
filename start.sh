#!/usr/bin/env bash
# Start Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on one NVIDIA DGX Spark
# using the spark.cu engine (bare-metal C++17 / CUDA 13, GB10 sm_121a).
#
# Usage:
#   ./start.sh                 # prepare if needed, launch server, wait for /health, run smoke test
#   ./start.sh restart         # stop existing server, then start fresh
#   ./start.sh status          # print server state and /v1/models
#   DRY_RUN=1 ./start.sh       # print the resolved launch configuration without launching
#   ./start.sh [extra spark.cu flags]   # appended as SPARK_EXTRA_FLAGS
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  status)
    if [[ -f "$SPARKCU_PID_FILE" ]] && kill -0 "$(cat "$SPARKCU_PID_FILE")" 2>/dev/null; then
      echo "spark-cu running (pid $(cat "$SPARKCU_PID_FILE"))"
    else
      echo "spark-cu not running"
    fi
    curl -sf -m 5 "http://127.0.0.1:${PORT}/v1/models" && echo "" || echo "not responding on :${PORT}"
    exit 0
    ;;
  -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
EXTRA_FLAGS="$*"
DRY="${DRY_RUN:-0}"

running() {
  [[ -f "$SPARKCU_PID_FILE" ]] && kill -0 "$(cat "$SPARKCU_PID_FILE")" 2>/dev/null
}

if (( ! DRY )) && [[ "$MODE" == "start" ]] && running; then
  log "spark-cu is already running on :$PORT. Use './start.sh restart' or './stop.sh'."
  exit 0
fi

if (( ! DRY )); then
  if ! running && curl -fs --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
    die "An existing server is using :$PORT. Stop it before starting."
  fi
  ./scripts/prepare-sparkcu.sh
fi

if (( ! DRY )) && [[ "$MODE" == "restart" ]]; then
  ./stop.sh
fi

if (( ! DRY )) && [[ "$DROP_CACHES" == "1" ]]; then
  if [[ -w /proc/sys/vm/drop_caches ]]; then
    log "Flushing Linux page cache before UMA allocation"
    sync && echo 3 > /proc/sys/vm/drop_caches
  elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    log "Flushing Linux page cache before UMA allocation (sudo)"
    sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  else
    warn "Skipping drop_caches (no root/passwordless sudo). Run 'sudo sh -c \"sync; echo 3 > /proc/sys/vm/drop_caches\"' for maximum KV headroom."
  fi
fi

# Resolve the serving environment for the upstream launcher (shell env wins there).
export MODEL_DIR DFLASH_DIR EAGLE3_FILE
[[ -n "${FITQ_EORA_FILE:-}" ]] && export FITQ_EORA_FILE
export SPARK_PROFILE SPARK_PORT="$PORT" SPARK_HOST="$HOST" SPARK_SERVED_NAME
export SPARK_MAX_SEQ SPARK_KV_TOKENS SPARK_MAX_BATCH SPARK_BATCH_MTP SPARK_DFLASH_BLOCK
export SPARK_NO_GLOBAL_SAM
if [[ -n "$EXTRA_FLAGS" ]]; then
  export SPARK_EXTRA_FLAGS="$EXTRA_FLAGS"
fi

LAUNCH="$SPARKCU_SRC_DIR/scripts/launch.sh"

if (( DRY )); then
  echo "MODEL_DIR=$MODEL_DIR"
  echo "DFLASH_DIR=$DFLASH_DIR"
  echo "EAGLE3_FILE=$EAGLE3_FILE"
  echo "SPARK_PROFILE=$SPARK_PROFILE SPARK_PORT=$PORT SPARK_HOST=$HOST SPARK_SERVED_NAME=$SERVED_NAME"
  echo "SPARK_MAX_SEQ=$SPARK_MAX_SEQ SPARK_KV_TOKENS=$SPARK_KV_TOKENS SPARK_MAX_BATCH=$SPARK_MAX_BATCH SPARK_BATCH_MTP=$SPARK_BATCH_MTP"
  echo "exec $LAUNCH"
  exit 0
fi

mkdir -p "$STATE_DIR"
log "Starting spark.cu ($SERVED_NAME, preset=$SPARK_PROFILE, context=$SPARK_MAX_SEQ, port=$PORT)"
nohup "$LAUNCH" >"$SPARKCU_LOG_FILE" 2>&1 &
echo $! > "$SPARKCU_PID_FILE"

API_HOST="$HOST"; [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]] && API_HOST="127.0.0.1"
URL="http://${API_HOST}:${PORT}"

log "Waiting up to ${WAIT_TIMEOUT}s for ${URL}/health"
startup_logs() {
  tail -n 60 "$SPARKCU_LOG_FILE" >&2 || true
}
waited=0
until curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; do
  if ! running; then
    startup_logs
    die "spark-cu exited during startup"
  fi
  if (( waited >= WAIT_TIMEOUT )); then
    startup_logs
    die "Timed out after ${WAIT_TIMEOUT}s waiting for ${URL}/health"
  fi
  sleep 5
  waited=$((waited + 5))
done

log "Healthy after ${waited}s — running smoke test"
REPLY="$(curl -fsS -m 120 "${URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${SERVED_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"How many primes are there below 100? Reply briefly.\"}],\"reasoning_effort\":\"low\",\"temperature\":1.0,\"top_p\":0.95,\"min_p\":0.005,\"max_tokens\":256}")"

printf '%s' "$REPLY" | python3 -c '
import json, sys
d = json.load(sys.stdin)
msg = d["choices"][0]["message"]
u = d.get("usage", {})
content = (msg.get("content") or "").strip()
tokens = u.get("completion_tokens")
print(f"Smoke test OK: {content!r} (completion_tokens={tokens})")
'

log "Serving $SERVED_NAME at ${URL}/v1"
