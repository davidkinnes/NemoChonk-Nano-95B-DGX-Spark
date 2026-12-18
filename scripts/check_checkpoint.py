"""Check checkpoint layout before stopping a working server."""

import json
import sys
from pathlib import Path


def check(directory, variant):
    params = json.loads((directory / "params.json").read_text())
    nvfp4 = params.get("quantization", {}).get("routed_experts_qformat") == "nvfp4"
    if nvfp4 != (variant == "nvfp4"):
        raise ValueError(f"{directory} does not match MODEL_VARIANT={variant}. Check MODEL_DIR.")
    if not (directory / "tekken.json").stat().st_size:
        raise ValueError("Empty tokenizer")
    index = json.loads((directory / "consolidated.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards:
        raise ValueError("Empty shard index")
    size = 0
    for name in shards:
        shard = directory / name
        with shard.open("rb") as f:
            header = int.from_bytes(f.read(8), "little")
        payload = shard.stat().st_size - 8 - header
        if header <= 0 or payload <= 0:
            raise ValueError(f"Invalid shard {name}")
        size += payload
    if size != index.get("metadata", {}).get("total_size", size):
        raise ValueError("Incomplete weights. Shard sizes disagree with the checkpoint index.")


if __name__ == "__main__":
    try:
        check(Path(sys.argv[1]), sys.argv[2])
    except FileNotFoundError:
        sys.exit(2)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
