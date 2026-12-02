"""Verify that ROCm can execute PyTorch operations on the AMD GPU."""

import json
from pathlib import Path

import torch


def main() -> None:
    """Check the ROCm build, GPU availability, and matrix multiplication."""
    if not torch.version.hip:
        raise SystemExit("This PyTorch build has no AMD HIP support.")
    if not torch.cuda.is_available():
        raise SystemExit("AMD GPU is unavailable. Check the driver and ROCm.")

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    results = {}

    with torch.inference_mode():
        for dtype in (torch.float32, torch.float16):
            matrix = torch.full((256, 256), 0.125, device=device, dtype=dtype)
            product = matrix @ matrix
            torch.cuda.synchronize(device)
            expected = torch.full_like(product, 4.0)
            torch.testing.assert_close(product, expected)
            results[str(dtype)] = "passed"

    report = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "device": properties.name,
        "vram_bytes": properties.total_memory,
        "matrix_multiplication": results,
    }
    target = Path(__file__).resolve().parents[1] / "docs" / "gpu-check.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
