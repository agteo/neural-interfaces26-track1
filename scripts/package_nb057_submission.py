"""Package the audited NB-057 normalized-and-masked EEGNet checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import torch


CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-057\20261029T090135155264Z"
    r"\runs\nb-057-9cb7dafd6a6c56f46de2\best.ckpt"
)
EXPECTED_SHA256 = "22c76aa4d378c6f668b17d3c326b768ee98246052edffc5fab857ac64f34f8e8"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-057\submission-seed33"),
        help="Fresh external directory for the upload package",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite existing package directory: {output}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"NB-057 checkpoint not found: {CHECKPOINT}")
    checkpoint_sha = sha256(CHECKPOINT)
    if checkpoint_sha != EXPECTED_SHA256:
        raise RuntimeError(
            "NB-057 checkpoint checksum differs from the audited physical epoch-38 model: "
            f"{checkpoint_sha}"
        )

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    spatial_weight = state.get("model.conv_spatial.parametrizations.weight.original")
    if spatial_weight is None or tuple(spatial_weight.shape) != (16, 1, 63, 1):
        raise RuntimeError(
            "NB-057 is not the expected 63-channel EEGNet checkpoint; found "
            f"{None if spatial_weight is None else tuple(spatial_weight.shape)}"
        )

    repo = Path(__file__).resolve().parents[1]
    submission_template = repo / "scripts" / "submission_nb057.py"
    if not submission_template.is_file():
        raise FileNotFoundError(f"NB-057 submission template not found: {submission_template}")

    output.mkdir(parents=True)
    submission = output / "submission.py"
    weights = output / "weights.pt"
    shutil.copy2(submission_template, submission)
    shutil.copy2(CHECKPOINT, weights)

    upload_zip = output.parent / "NB-057-seed33.zip"
    if upload_zip.exists():
        raise RuntimeError(f"Refusing to overwrite existing upload ZIP: {upload_zip}")
    with zipfile.ZipFile(upload_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(submission, submission.name)
        archive.write(weights, weights.name)

    provenance = {
        "label": "NB-057_EEGNet_seed33_normalized_masked_63ch",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_sha,
        "physical_checkpoint_state": {"epoch": 38, "global_step": 21957},
        "model": "EEGNet",
        "input_contract": {"n_chans": 63, "n_times": 120, "n_outputs": 1536},
        "inference_transform": {
            "per_window_channel_normalization": {"unbiased": False, "std_floor": 1e-4},
            "leading_zero_mask_samples": 24,
        },
        "package_files": {"submission.py": sha256(submission), "weights.pt": sha256(weights)},
        "upload_zip": str(upload_zip),
        "upload_zip_sha256": sha256(upload_zip),
        "public_reference": "NB-057: 16.15% subject-aggregated Top-5 on Gifford2022Large public evaluation; not a sealed-score estimate",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Ready for local replay: {upload_zip}")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
