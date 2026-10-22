"""Check that this project is using the expected Track 1 environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
import sys


EXPECTED = {
    "neuralbench": "0.4.0",
    "benchopt": "1.10.0",
    "exca": "0.5.29",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail unless PyTorch can use an NVIDIA CUDA device.",
    )
    args = parser.parse_args()

    failures: list[str] = []
    print(f"Python: {platform.python_version()} ({platform.system()} {platform.machine()})")
    if sys.version_info[:2] != (3, 12):
        failures.append("Python 3.12 is required")

    for package, expected in EXPECTED.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            failures.append(f"{package} is not installed")
            continue
        print(f"{package}: {actual}")
        if actual != expected:
            failures.append(f"{package} must be {expected}, found {actual}")

    try:
        import torch
    except ImportError:
        failures.append("torch is not installed")
    else:
        print(f"torch: {torch.__version__}")
        print(f"CUDA runtime: {torch.version.cuda or 'none'}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
        elif args.require_cuda:
            failures.append("CUDA was required but PyTorch cannot access it")

    if failures:
        print("\nEnvironment check failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
