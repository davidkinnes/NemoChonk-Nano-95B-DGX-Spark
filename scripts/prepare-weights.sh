#!/usr/bin/env bash
# Reuse a complete checkpoint or resume missing files before a restart.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

if python3 scripts/check_checkpoint.py "$MODEL_DIR" "$MODEL_VARIANT"; then
  log "Using $MODEL_VARIANT weights in $MODEL_DIR"
  exit 0
else
  # Only missing files permit a download. Never replace a different model.
  [[ $? == 2 ]] || die "Invalid checkpoint in $MODEL_DIR"
fi

log "Downloading $MODEL_ID at $MODEL_REVISION into $MODEL_DIR"
mkdir -p "$MODEL_DIR"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
download='
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], max_workers=4)
'
if [[ "$BACKEND" == vllm ]]; then
  docker run --rm -e HF_HUB_DISABLE_XET -e HF_HUB_DOWNLOAD_TIMEOUT -e HF_TOKEN \
    -v "$MODEL_DIR:/target" --entrypoint python3 "$IMAGE" \
    -c "$download" "$MODEL_ID" "$MODEL_REVISION" /target
elif command -v hf >/dev/null; then
  hf download "$MODEL_ID" --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR"
elif python3 -c 'import huggingface_hub' 2>/dev/null; then
  python3 -c "$download" "$MODEL_ID" "$MODEL_REVISION" "$MODEL_DIR"
else
  die "Install huggingface_hub or set MODEL_DIR to an existing $MODEL_VARIANT checkpoint"
fi
python3 scripts/check_checkpoint.py "$MODEL_DIR" "$MODEL_VARIANT"
