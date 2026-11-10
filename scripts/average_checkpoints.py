"""NB-086: uniform weight averaging of one run's per-epoch candidate checkpoints.

The 200-image batch-rank proxy is flat (within about 0.003) from epoch 25 to 89
in NB-079 and NB-085, so the epoch it selects is noise.  Averaging the weights
of every candidate in an epoch range removes that choice and usually lands in
a flatter region of the loss surface.

CPU only; no training.  Floating-point tensors (weights, BatchNorm affine
parameters and running statistics, the CLIP temperature) are averaged
uniformly; integer tensors (``num_batches_tracked``) are taken from the last
candidate.  Averaged BatchNorm running statistics are an approximation; the
large-gallery evaluation of the result is the check.

The output is written beside ``config.yaml`` in the run directory so that
``large_gallery_eval.py`` and ``package_sealed_submission.py`` find the run's
configuration and manifest.  It holds only tensors and plain values, so it
loads with ``torch.load(weights_only=True)``.  A JSON sidecar records every
source checkpoint's epoch, step and SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="runs/<uid> directory holding candidates/ and config.yaml")
    parser.add_argument("--first-epoch", type=int, default=30)
    parser.add_argument("--last-epoch", type=int, default=89)
    parser.add_argument("--output-name", help="default: averaged-epochs-<first>-<last>.ckpt")
    args = parser.parse_args()

    run = args.run.resolve()
    if not (run / "config.yaml").is_file():
        raise SystemExit(f"{run} has no config.yaml; pass the runs/<uid> directory")
    paths = sorted((run / "candidates").glob("candidate-step=*.ckpt"))
    if not paths:
        raise SystemExit(f"no candidates in {run / 'candidates'}")

    selected: list[tuple[int, int, Path]] = []
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=False)
        if args.first_epoch <= state["epoch"] <= args.last_epoch:
            selected.append((state["epoch"], state["global_step"], path))
    selected.sort()
    epochs = [e for e, _, _ in selected]
    expected = list(range(args.first_epoch, args.last_epoch + 1))
    if epochs != expected:
        raise SystemExit(f"candidate epochs {epochs} do not cover {expected} exactly once")

    total: dict[str, torch.Tensor] = {}
    last_state: dict[str, torch.Tensor] = {}
    sources = []
    for epoch, step, path in selected:
        state_dict = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        if total and set(state_dict) != set(total):
            raise SystemExit(f"{path.name}: state_dict keys differ from the first candidate")
        for key, value in state_dict.items():
            if value.is_floating_point():
                total[key] = total.get(key, torch.zeros_like(value, dtype=torch.float64)) + value.double()
            else:
                total.setdefault(key, value)  # placeholder; replaced from the last candidate below
        last_state = state_dict
        sources.append({"epoch": epoch, "global_step": step, "file": path.name, "sha256": sha256(path)})

    n = len(selected)
    averaged = {
        key: (total[key] / n).to(last_state[key].dtype) if last_state[key].is_floating_point() else last_state[key].clone()
        for key in last_state
    }
    for key, value in averaged.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise SystemExit(f"non-finite values in averaged {key}")

    name = args.output_name or f"averaged-epochs-{args.first_epoch}-{args.last_epoch}.ckpt"
    output = run / name
    last_epoch, last_step, _ = selected[-1]
    torch.save({"state_dict": averaged, "epoch": last_epoch, "global_step": last_step}, output)
    provenance = {
        "experiment": "NB-086",
        "method": "uniform average of floating-point tensors; integer tensors from the last candidate",
        "run": str(run),
        "epochs": [args.first_epoch, args.last_epoch],
        "n_checkpoints": n,
        "output": str(output),
        "output_sha256": sha256(output),
        "sources": sources,
    }
    output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    final = run / "final-training.ckpt"
    if final.is_file():
        final_state = torch.load(final, map_location="cpu", weights_only=False)["state_dict"]
        drift = {
            key: float((averaged[key] - final_state[key]).norm() / (final_state[key].norm() + 1e-12))
            for key in averaged if averaged[key].is_floating_point() and averaged[key].dim() > 1
        }
        print("relative distance of the average from final-training.ckpt (weight tensors):")
        for key, value in drift.items():
            print(f"  {key}: {value:.4f}")
    print(f"averaged {n} checkpoints (epochs {args.first_epoch}-{args.last_epoch}) -> {output}")
    print(f"sha256 {provenance['output_sha256']}")


if __name__ == "__main__":
    main()
