#!/usr/bin/env bash
# Gracefully stop the spark-cu server started by start.sh.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

if [[ ! -f "$SPARKCU_PID_FILE" ]] || ! kill -0 "$(cat "$SPARKCU_PID_FILE")" 2>/dev/null; then
  rm -f "$SPARKCU_PID_FILE"
  log "spark-cu is not running"
  exit 0
fi

pid="$(cat "$SPARKCU_PID_FILE")"
if (( FORCE )); then
  log "Force-stopping spark-cu (pid $pid)"
  kill -9 "$pid" 2>/dev/null || true
else
  log "Stopping spark-cu (pid $pid, timeout ${STOP_TIMEOUT}s)"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 "$STOP_TIMEOUT"); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    warn "spark-cu did not stop within ${STOP_TIMEOUT}s; force-killing"
    kill -9 "$pid" 2>/dev/null || true
  fi
fi
rm -f "$SPARKCU_PID_FILE"
log "Stopped spark-cu"
