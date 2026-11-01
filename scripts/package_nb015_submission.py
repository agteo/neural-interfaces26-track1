"""Export the retained NB-015 EEGNet checkpoint as a Track 1 upload ZIP.

The ZIP deliberately contains only ``submission.py`` and ``weights.pt`` at its
root.  Provenance stays beside the ZIP in the external results directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import torch


CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-015\20261027T015825662720Z"
    r"\runs\nb015-096bf83814ebd7c42332\best.ckpt"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-015\submission-seed35"),
        help="Fresh external directory for the upload package",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite an existing package directory: {output}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"NB-015 checkpoint not found: {CHECKPOINT}")

    repo = Path(__file__).resolve().parents[1]
    template = repo / "results" / "NB-004" / "submission-seed33" / "submission.py"
    if not template.is_file():
        raise FileNotFoundError(f"Validated EEGNet submission template not found: {template}")

    # Verify this is the expected Lightning EEGNet state before copying it.
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    model_keys = [key for key in state if key.startswith("model.")]
    if not model_keys or any("loss." in key for key in model_keys):
        raise RuntimeError("NB-015 checkpoint does not contain the expected plain EEGNet model state")
    spatial_weight = state.get("model.conv_spatial.parametrizations.weight.original")
    if spatial_weight is None or spatial_weight.ndim != 4:
        raise RuntimeError("Cannot determine the EEGNet input-channel count from the checkpoint")
    if spatial_weight.shape[2] != 63:
        raise RuntimeError(
            "Refusing to package an incompatible checkpoint: this submission interface "
            f"requires 63 EEG channels, but NB-015 was trained with {spatial_weight.shape[2]}. "
            "Train a 63-channel model (for example NB-050) instead of padding or truncating weights."
        )

    output.mkdir(parents=True)
    submission = output / "submission.py"
    weights = output / "weights.pt"
    shutil.copy2(template, submission)
    shutil.copy2(CHECKPOINT, weights)

    upload_zip = output.parent / "NB-015-seed35.zip"
    if upload_zip.exists():
        raise RuntimeError(f"Refusing to overwrite an existing upload ZIP: {upload_zip}")
    with zipfile.ZipFile(upload_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(submission, submission.name)
        archive.write(weights, weights.name)

    provenance = {
        "label": "NB-015_EEGNet_seed35_high-exposure",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "checkpoint_epoch": 39,
        "model": "EEGNet",
        "input_contract": {"n_chans": 32, "n_times": 120, "n_outputs": 1536},
        "package_files": {"submission.py": sha256(submission), "weights.pt": sha256(weights)},
        "upload_zip": str(upload_zip),
        "upload_zip_sha256": sha256(upload_zip),
        "public_reference": "NB-015: 13.15% subject-aggregated Top-5 on its public 200-image gallery; not a sealed-score estimate",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Ready to validate/upload: {upload_zip}")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
