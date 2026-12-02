"""Inspect the config and Safetensors headers without loading tensors."""

import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3-1.7B"


def main() -> None:
    """Summarize tensor shapes and confirm that they match the index."""
    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    index = json.loads(
        (MODEL / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    tensors = {}
    for filename in sorted(set(index["weight_map"].values())):
        with (MODEL / filename).open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if length > 100_000_000:
                raise ValueError("Unexpectedly large Safetensors header")
            header = json.loads(stream.read(length))
        for name, value in header.items():
            if name != "__metadata__":
                if (
                    name in tensors
                    or index["weight_map"].get(name) != filename
                ):
                    raise ValueError(f"Unexpected tensor: {name}")
                tensors[name] = value
    if set(tensors) != set(index["weight_map"]):
        raise ValueError("Tensor index mismatch")
    report = {
        "method": "Config and Safetensors headers only; no model execution",
        "config": config,
        "stored_tensor_count": len(tensors),
        "stored_parameter_count": sum(
            math.prod(t["shape"]) for t in tensors.values()
        ),
        "dtypes": sorted({t["dtype"] for t in tensors.values()}),
        "embedding": tensors.get("model.embed_tokens.weight"),
        "layer_0": {
            k: v for k, v in tensors.items() if k.startswith("model.layers.0.")
        },
        "final_norm": tensors.get("model.norm.weight"),
        "lm_head_stored_separately": "lm_head.weight" in tensors,
    }
    target = ROOT / "docs" / "weight-inspection.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Inspected {len(tensors)} tensors; "
        f"{report['stored_parameter_count']:,} stored parameters"
    )
    print(target)


if __name__ == "__main__":
    main()
