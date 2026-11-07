"""Package a normalized-and-masked EEGNet checkpoint for Codabench.

Generic version of ``package_nb057_submission.py``: any experiment, any channel
count.  The ZIP holds only root-level ``submission.py`` and ``weights.pt``.
Provenance (checkpoint SHA-256, state epoch/step, channel count) is written
beside the ZIP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--label", required=True, help="e.g. NB-078-seed34")
    parser.add_argument("--n-chans", type=int, required=True, help="expected input channels (32 for Xu2025/sealed)")
    parser.add_argument("--output", type=Path, required=True, help="fresh package directory; the ZIP is written beside it")
    parser.add_argument("--expected-sha256", help="refuse to package if the checkpoint hash differs")
    parser.add_argument("--center-vector", type=Path,
                        help="NPZ/NPY with a (1536,) center vector (key 'center' for NPZ) stored in weights.pt as 'center_vector'")
    parser.add_argument("--center-scale", type=float, default=1.0, help="multiply the stored center vector by this factor")
    parser.add_argument("--ch-names", type=Path,
                        help="JSON with key 'ch_names': the training electrode order, stored in weights.pt so the wrapper "
                             "can permute the platform's channels by name (default: results/gallery/xu2025-channels.json)")
    parser.add_argument("--no-ch-names", action="store_true", help="do not store training channel names (legacy layout)")
    parser.add_argument("--model-kwargs", help="JSON EEGNet constructor overrides; default: brain_model_config.kwargs from the "
                                               "run-time config.yaml beside the checkpoint")
    args = parser.parse_args()

    ckpt_path = args.checkpoint.resolve()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite existing package directory: {output}")
    upload_zip = output.parent / f"{args.label}.zip"
    if upload_zip.exists():
        raise RuntimeError(f"Refusing to overwrite existing upload ZIP: {upload_zip}")
    checkpoint_sha = sha256(ckpt_path)
    if args.expected_sha256 and checkpoint_sha.lower() != args.expected_sha256.lower():
        raise RuntimeError(f"Checkpoint checksum mismatch: {checkpoint_sha}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    if args.model_kwargs is not None:
        model_kwargs = json.loads(args.model_kwargs)
    else:
        import yaml

        run_config = ckpt_path.parent / "config.yaml"
        if not run_config.is_file():
            run_config = ckpt_path.parent.parent / "config.yaml"
        model_kwargs = {}
        if run_config.is_file():
            model_kwargs = dict((yaml.safe_load(run_config.read_text(encoding="utf-8")).get("brain_model_config") or {}).get("kwargs") or {})
    model_kwargs = {str(key): int(value) for key, value in model_kwargs.items()}
    f1 = model_kwargs.get("F1", 8)
    depth = model_kwargs.get("D", 2)
    spatial = state.get("model.conv_spatial.parametrizations.weight.original")
    if spatial is None or tuple(spatial.shape) != (f1 * depth, 1, args.n_chans, 1):
        raise RuntimeError(
            f"Expected a {args.n_chans}-channel EEGNet checkpoint with F1*D={f1 * depth}; found "
            f"{None if spatial is None else tuple(spatial.shape)}"
        )

    template = Path(__file__).resolve().parent / "submission_eegnet_norm_mask.py"
    output.mkdir(parents=True)
    submission, weights = output / "submission.py", output / "weights.pt"
    shutil.copy2(template, submission)
    center_provenance = None
    ch_names = None
    if not args.no_ch_names:
        ch_path = args.ch_names or Path(__file__).resolve().parents[1] / "results" / "gallery" / "xu2025-channels.json"
        ch_names = json.loads(ch_path.read_text(encoding="utf-8"))["ch_names"]
        if len(ch_names) != args.n_chans:
            raise RuntimeError(f"{ch_path} lists {len(ch_names)} channels but --n-chans is {args.n_chans}")
    if args.center_vector is None and ch_names is None and not model_kwargs:
        shutil.copy2(ckpt_path, weights)
    else:
        import numpy as np

        center = None
        if args.center_vector is not None:
            loaded = np.load(args.center_vector, allow_pickle=False)
            center = np.asarray(loaded["center"] if hasattr(loaded, "files") else loaded, dtype=np.float32).reshape(-1)
            if center.shape != (1536,) or not np.isfinite(center).all():
                raise RuntimeError("center vector must be a finite (1536,) array")
            center = center * args.center_scale
            center_provenance = {
                "source": str(args.center_vector.resolve()),
                "source_sha256": sha256(args.center_vector),
                "scale": args.center_scale,
                "norm": float(np.linalg.norm(center)),
                "policy": "output = L2-normalize(EEGNet(x)) - center_vector; vector derived from training-image targets only",
            }
        slim = {
            "state_dict": {key: value for key, value in state.items() if key.startswith("model.")},
            "epoch": checkpoint.get("epoch"),
            "global_step": checkpoint.get("global_step"),
        }
        if center is not None:
            slim["center_vector"] = torch.from_numpy(center)
        if ch_names is not None:
            slim["ch_names"] = list(ch_names)
        if model_kwargs:
            slim["model_kwargs"] = model_kwargs
        torch.save(slim, weights)
    with zipfile.ZipFile(upload_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(submission, submission.name)
        archive.write(weights, weights.name)

    provenance = {
        "label": args.label,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": checkpoint_sha,
        "physical_checkpoint_state": {"epoch": checkpoint.get("epoch"), "global_step": checkpoint.get("global_step")},
        "model": "EEGNet",
        "model_kwargs": model_kwargs,
        "input_contract": {"n_chans": args.n_chans, "n_times": 120, "n_outputs": 1536},
        "inference_transform": {
            "per_window_channel_normalization": {"unbiased": False, "std_floor": 1e-4},
            "leading_zero_mask_samples": 24,
            "output_centering": center_provenance,
            "training_ch_names": ch_names,
            "channel_policy": "wrapper permutes meta['ch_names'] into this order by canonical name; falls back to native order with a warning" if ch_names else "native order assumed",
        },
        "package_files": {"submission.py": sha256(submission), "weights.pt": sha256(weights)},
        "upload_zip": str(upload_zip),
        "upload_zip_sha256": sha256(upload_zip),
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
