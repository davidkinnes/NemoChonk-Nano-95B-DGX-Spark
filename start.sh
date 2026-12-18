#!/usr/bin/env bash
# Start Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on a single NVIDIA DGX Spark (GB10 sm_121).
#
# Usage:
#   ./start.sh                 # prepare if needed, launch server, wait for /health, run smoke test
#   ./start.sh restart         # stop existing container, then start fresh
#   ./start.sh status          # print container state and /v1/models
#   DRY_RUN=1 ./start.sh       # print docker command without launching
#   ./start.sh [extra vllm serve flags]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  status)
    if [[ "$BACKEND" == "tensorfold" ]]; then
      if [[ -f "$TENSORFOLD_PID_FILE" ]] && kill -0 "$(cat "$TENSORFOLD_PID_FILE")" 2>/dev/null; then
        echo "tensorfold-mistral5 running (pid $(cat "$TENSORFOLD_PID_FILE"))"
      else
        echo "tensorfold-mistral5 not running"
      fi
    else
      docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}"
    fi
    curl -sf -m 5 "http://127.0.0.1:${PORT}/v1/models" && echo "" || echo "not responding on :${PORT}"
    exit 0
    ;;
  -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
USER_ARGS=("$@")
DRY="${DRY_RUN:-0}"

running() {
  if [[ "$BACKEND" == "tensorfold" ]]; then
    [[ -f "$TENSORFOLD_PID_FILE" ]] && kill -0 "$(cat "$TENSORFOLD_PID_FILE")" 2>/dev/null
  else
    [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" == "true" ]]
  fi
}

if (( ! DRY )) && [[ "$MODE" == "start" ]] && running; then
  log "$BACKEND backend is already running on :$PORT. Use './start.sh restart' or './stop.sh'."
  exit 0
fi

if (( ! DRY )); then
  if [[ "$BACKEND" == "tensorfold" ]]; then
    if [[ ! -x "$TENSORFOLD_BIN_DIR/tensorfold-mistral5" || ! -f "$TENSORFOLD_BIN_DIR/mistral5_ops.cubin" || ! -f "$MODEL_DIR/params.json" ]]; then
      ./scripts/prepare-tensorfold.sh
    fi
  else
    if ! docker image inspect "$IMAGE" >/dev/null 2>&1 || [[ ! -f "$MODEL_DIR/params.json" ]]; then
      ./scripts/prepare.sh
    fi
  fi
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

if [[ "$BACKEND" == "tensorfold" ]]; then
  TF_CMD=("$TENSORFOLD_BIN_DIR/tensorfold-mistral5" "$MODEL_DIR" "$TENSORFOLD_BIN_DIR/mistral5_ops.cubin" "$PORT" "$CONTEXT" "$SLOTS")
  if (( DRY )); then
    printf 'TENSORFOLD_LEARNED_DSA=%q ' "$TENSORFOLD_LEARNED_DSA"
    printf '%q ' "${TF_CMD[@]}"
    echo ""
    exit 0
  fi
  mkdir -p "$STATE_DIR"
  log "Starting TensorFold Mistral 5 ($SERVED_NAME, context=$CONTEXT, slots=$SLOTS, learned_dsa=$TENSORFOLD_LEARNED_DSA, port=$PORT)"
  nohup env TENSORFOLD_LEARNED_DSA="$TENSORFOLD_LEARNED_DSA" "${TF_CMD[@]}" >"$TENSORFOLD_LOG_FILE" 2>&1 &
  echo $! > "$TENSORFOLD_PID_FILE"
else
  VLLM_ARGS=(
    serve /models
    --served-model-name "$SERVED_NAME"
    --host "$HOST"
    --port "$PORT"
    --tokenizer-mode mistral
    --config-format mistral
    --load-format mistral
    --moe-backend "$MOE_BACKEND"
    --reasoning-parser mistral
    --tool-call-parser mistral
    --enable-auto-tool-choice
    --max-model-len "$CONTEXT"
    --max-num-seqs "$SLOTS"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  )

  if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
    VLLM_ARGS+=(--language-model-only)
  fi

  if [[ "${MTP_TOKENS:-0}" =~ ^[1-9][0-9]*$ ]]; then
    VLLM_ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_TOKENS}}")
  fi

  if [[ -n "$API_KEY" ]]; then
    VLLM_ARGS+=(--api-key "$API_KEY")
  fi

  DOCKER_CMD=(
    docker run -d
    --name "$CONTAINER_NAME"
    --restart unless-stopped
    --gpus all
    --ipc=host
    --network host
    --shm-size 32g
    --ulimit memlock=-1
    -v "$MODEL_DIR:/models:ro"
    -v "$CACHE_DIR:/root/.cache"
    "$IMAGE"
    "${VLLM_ARGS[@]}"
    "${USER_ARGS[@]}"
  )

  if (( DRY )); then
    printf '%q ' "${DOCKER_CMD[@]}"
    echo ""
    exit 0
  fi

  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  log "Starting $CONTAINER_NAME ($SERVED_NAME, context=$CONTEXT, slots=$SLOTS, moe=$MOE_BACKEND, mtp=$MTP_TOKENS, port=$PORT)"
  "${DOCKER_CMD[@]}" >/dev/null
fi

API_HOST="$HOST"; [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]] && API_HOST="127.0.0.1"
URL="http://${API_HOST}:${PORT}"

log "Waiting up to ${WAIT_TIMEOUT}s for ${URL}/health (first boot compiles FlashInfer JIT kernels once and caches them in $CACHE_DIR)"
waited=0
until curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; do
  if ! running; then
    docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
    die "$CONTAINER_NAME exited during startup"
  fi
  if (( waited >= WAIT_TIMEOUT )); then
    docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
    die "Timed out after ${WAIT_TIMEOUT}s waiting for ${URL}/health"
  fi
  sleep 5
  waited=$((waited + 5))
done

log "Healthy after ${waited}s — running smoke test"
AUTH_HEADER=()
[[ -n "$API_KEY" ]] && AUTH_HEADER=(-H "Authorization: Bearer $API_KEY")
REPLY="$(curl -fsS -m 120 "${URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  "${AUTH_HEADER[@]}" \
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
