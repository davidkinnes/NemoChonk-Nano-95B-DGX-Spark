#!/usr/bin/env bash
# Download the stock checkpoint and the v11-crown drafters, reusing complete files.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

mkdir -p "$MODELS_DIR"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
[[ -n "${HF_TOKEN:-}" ]] && export HF_TOKEN

download() {  # download <repo> <local-filename> <target-dir>
  local repo="$1" name="$2" target="$3"
  [[ -e "$target/$name" ]] && return 0
  if command -v hf >/dev/null; then
    hf download "$repo" "$name" --local-dir "$target"
  elif python3 -c 'import huggingface_hub' 2>/dev/null; then
    python3 - "$repo" "$name" "$target" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
repo, name, target = sys.argv[1:4]
hf_hub_download(repo, name, local_dir=target)
EOF
  else
    die "Install the Hugging Face CLI (pip install -U huggingface_hub) or set MODEL_DIR to an existing checkpoint"
  fi
}

log "Downloading $MODEL_ID into $MODEL_DIR"
[[ -e "$MODEL_DIR/params.json" ]] || {
  if command -v hf >/dev/null; then
    hf download "$MODEL_ID" --local-dir "$MODEL_DIR"
  else
    python3 - "$MODEL_ID" "$MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], max_workers=4)
EOF
  fi
}

log "Downloading $DFLASH_REPO drafter into $DFLASH_DIR"
download "$DFLASH_REPO" "model.safetensors" "$DFLASH_DIR"

log "Downloading $EAGLE3_REPO drafter into $MODELS_DIR"
download "$EAGLE3_REPO" "eagle3_v10_crown.safetensors" "$MODELS_DIR"

log "Checkpoint and drafters ready"
