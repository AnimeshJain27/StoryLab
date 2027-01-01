"""Verify float32 matrix multiplication and backpropagation on CPU or MPS."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    args = parser.parse_args()

    report = {
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "hardware_model": subprocess.run(
            ["sysctl", "-n", "hw.model"], capture_output=True, text=True
        ).stdout.strip() if sys.platform == "darwin" else None,
        "pytorch": torch.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "device": args.device,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.device == "mps" and not report["mps_available"]:
        raise SystemExit("MPS is unavailable in this process.")

    matrix = torch.arange(1, 5, dtype=torch.float32).reshape(2, 2)
    weights = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
    inputs = matrix.to(args.device).requires_grad_()
    product = inputs @ weights.to(args.device)
    product.sum().backward()
    torch.testing.assert_close(product.cpu(), matrix @ weights)
    torch.testing.assert_close(inputs.grad.cpu(), torch.tensor([[2.0, 3.0]] * 2))
    report["matmul_backward"] = "passed"
    output = Path(os.environ.get("LAB", ".storylab")) / "runs" / "hardware" / f"{args.device}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Matrix multiplication and backward pass passed on {args.device}.")


if __name__ == "__main__":
    main()
