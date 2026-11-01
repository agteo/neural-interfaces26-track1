"""Export the verified NB-050 63-channel EEGNet checkpoint as a Track 1 ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import torch


CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-050\20261028T145028846079Z"
    r"\runs\nb-050-4557d95c89f2d356d685\best.ckpt"
)
EXPECTED_SHA256 = "ab8edb9b9247821bcfad746a4db39acf2f6964330c5981f05218880aa968f304"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-050\submission-seed33"),
        help="Fresh external directory for the upload package",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite existing package directory: {output}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"NB-050 checkpoint not found: {CHECKPOINT}")
    checkpoint_sha = sha256(CHECKPOINT)
    if checkpoint_sha != EXPECTED_SHA256:
        raise RuntimeError(
            "NB-050 checkpoint checksum differs from the audited physical epoch-38 model: "
            f"{checkpoint_sha}"
        )

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    spatial_weight = state.get("model.conv_spatial.parametrizations.weight.original")
    if spatial_weight is None or tuple(spatial_weight.shape) != (16, 1, 63, 1):
        raise RuntimeError(
            "NB-050 is not the expected 63-channel EEGNet checkpoint; found "
            f"{None if spatial_weight is None else tuple(spatial_weight.shape)}"
        )

    repo = Path(__file__).resolve().parents[1]
    template = repo / "results" / "NB-004" / "submission-seed33" / "submission.py"
    if not template.is_file():
        raise FileNotFoundError(f"Validated 63-channel submission template not found: {template}")

    output.mkdir(parents=True)
    submission = output / "submission.py"
    weights = output / "weights.pt"
    shutil.copy2(template, submission)
    shutil.copy2(CHECKPOINT, weights)

    upload_zip = output.parent / "NB-050-seed33.zip"
    if upload_zip.exists():
        raise RuntimeError(f"Refusing to overwrite existing upload ZIP: {upload_zip}")
    with zipfile.ZipFile(upload_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(submission, submission.name)
        archive.write(weights, weights.name)

    provenance = {
        "label": "NB-050_EEGNet_seed33_high-exposure_63ch",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_sha,
        "physical_checkpoint_state": {"epoch": 38, "global_step": 21957},
        "model": "EEGNet",
        "input_contract": {"n_chans": 63, "n_times": 120, "n_outputs": 1536},
        "package_files": {"submission.py": sha256(submission), "weights.pt": sha256(weights)},
        "upload_zip": str(upload_zip),
        "upload_zip_sha256": sha256(upload_zip),
        "public_reference": "NB-050: 13.60% subject-aggregated Top-5 on Gifford2022Large public evaluation; not a sealed-score estimate",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Ready to validate/upload: {upload_zip}")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
