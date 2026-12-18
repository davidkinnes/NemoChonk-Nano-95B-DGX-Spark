#!/usr/bin/env bash
# Gracefully stop the nemochonk-nano container so /dev/shm segments are cleaned up.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

if [[ "$BACKEND" == "tensorfold" ]]; then
  if [[ -f "$TENSORFOLD_PID_FILE" ]] && kill -0 "$(cat "$TENSORFOLD_PID_FILE")" 2>/dev/null; then
    pid="$(cat "$TENSORFOLD_PID_FILE")"
    log "Stopping TensorFold tensorfold-mistral5 (pid $pid)"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$pid" 2>/dev/null || true
    rm -f "$TENSORFOLD_PID_FILE"
    log "Stopped tensorfold-mistral5"
  else
    rm -f "$TENSORFOLD_PID_FILE"
    log "tensorfold-mistral5 is not running"
  fi
  exit 0
fi

if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "$CONTAINER_NAME is not present"
  exit 0
fi

if (( FORCE )); then
  docker rm -f "$CONTAINER_NAME" >/dev/null
  log "Force-removed $CONTAINER_NAME"
else
  log "Stopping $CONTAINER_NAME (timeout ${STOP_TIMEOUT}s)"
  docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null || true
  docker rm -f "$CONTAINER_NAME" >/dev/null || true
  log "Stopped $CONTAINER_NAME"
fi
