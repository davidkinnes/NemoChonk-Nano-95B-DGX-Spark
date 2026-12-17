#!/usr/bin/env bash
# Gracefully stop the nemochonk-nano container so /dev/shm segments are cleaned up.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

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
