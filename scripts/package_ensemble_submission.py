"""Package a per-window EEGNet ensemble (an ``ensemble_predictions.py --per-window`` run) for Codabench.

Reads the ensemble's ``ensemble.json`` (member large-gallery evaluations and
their mean window norms).  For each member it takes the exact checkpoint that
evaluation used (from the evaluation's ``collection.json``), verifies its
SHA-256, checks the member was evaluated with the shared input contract
(normalization, 24-sample mask, native Xu2025 channel order) and stores its
EEGNet weights, constructor kwargs (from the run's ``config.yaml``) and scale.

The ZIP holds only root-level ``submission.py`` (``submission_eegnet_ensemble.py``)
and ``weights.pt``; ``provenance.json`` is written beside it.

    python scripts/package_ensemble_submission.py --ensemble results/ENS-002/E11 \\
        --label E11-ensemble --output submission/E11-ensemble
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
CHANNELS = REPO / "results" / "gallery" / "xu2025-channels.json"
FORMAT = "eegnet-ensemble-v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path: str) -> Path:
    p = Path(path.replace("\\", "/"))
    return p if p.is_absolute() else REPO / p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ensemble", type=Path, required=True, help="ensemble_predictions.py --per-window output directory")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True, help="fresh package directory; the ZIP is written beside it")
    parser.add_argument("--extra-member", action="append", default=[], type=Path,
                        help="NB-115: another large_gallery_eval.py artifact to append (e.g. a final model that cannot "
                             "be evaluated on the ensemble's participants); its scale is its own mean window norm")
    args = parser.parse_args()

    output = args.output.resolve()
    upload_zip = output.parent / f"{args.label}.zip"
    if output.exists() or upload_zip.exists():
        raise RuntimeError(f"Refusing to overwrite {output} or {upload_zip}")
    ensemble = json.loads((args.ensemble / "ensemble.json").read_text(encoding="utf-8"))
    if not ensemble.get("per_window"):
        raise RuntimeError("only --per-window ensembles can be packaged (query mode is not a per-window function)")
    scales = dict(ensemble["model_mean_window_norm"])
    evaluations = list(ensemble["models"])
    for extra in args.extra_member:
        key = str(extra)
        if key in scales:
            raise RuntimeError(f"{extra} is already a member")
        pred = np.load(resolve(key) / "predictions.npz", allow_pickle=False)["pred"]
        norm_sum = 0.0
        for start in range(0, len(pred), 32768):  # same as ensemble_predictions.py
            norm_sum += float(np.linalg.norm(pred[start:start + 32768].astype(np.float32), axis=1).sum())
        scales[key] = norm_sum / len(pred)
        evaluations.append(key)
        del pred
    ch_names = json.loads(CHANNELS.read_text(encoding="utf-8"))["ch_names"]
    assert len(ch_names) == 32

    members, provenance_members = [], []
    for evaluation in evaluations:
        collection = json.loads((resolve(evaluation) / "collection.json").read_text(encoding="utf-8"))
        ckpt = Path(collection["checkpoint"])
        digest = sha256(ckpt)
        if digest != collection["checkpoint_sha256"]:
            raise RuntimeError(f"{ckpt}: SHA-256 {digest} differs from the evaluated {collection['checkpoint_sha256']}")
        if not (collection["per_window_channel_normalize"] and collection["pre_stimulus_mask_samples"] == 24
                and collection["channel_order"] == "native" and list(collection["channels_native"]) == ch_names):
            raise RuntimeError(f"{evaluation}: evaluated with a different input contract")
        config = yaml.safe_load(Path(collection["source_runtime_config"]).read_text(encoding="utf-8"))
        brain = config["brain_model_config"]
        data = config["data"]
        if brain["name"] != "EEGNet" or data["neuro"]["frequency"] != 120.0 or data["start"] != -0.2 or data["duration"] != 1.0:
            raise RuntimeError(f"{evaluation}: not a 120 Hz, -0.2..0.8 s EEGNet")
        kwargs = {str(k): (int(v) if isinstance(v, int) else float(v)) for k, v in (brain.get("kwargs") or {}).items()}
        checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = {k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone()
                 for k, v in checkpoint["state_dict"].items() if k.startswith("model.")}
        if not state:
            raise RuntimeError(f"{ckpt}: no model.* weights")
        scale = float(scales[evaluation])
        name = ckpt.parts[ckpt.parts.index("results") + 1]
        members.append({"name": name, "model_kwargs": kwargs, "scale": scale, "state_dict": state})
        provenance_members.append({"name": name, "evaluation": evaluation, "checkpoint": str(ckpt),
                                   "checkpoint_sha256": digest, "model_kwargs": kwargs, "scale": scale})
        print(f"{name}: {ckpt.name} {digest[:8]} kwargs={kwargs} scale={scale:.4f}", flush=True)

    output.mkdir(parents=True)
    submission, weights = output / "submission.py", output / "weights.pt"
    shutil.copy2(Path(__file__).resolve().parent / "submission_eegnet_ensemble.py", submission)
    torch.save({"format": FORMAT, "ch_names": list(ch_names), "members": members}, weights)
    with zipfile.ZipFile(upload_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(submission, submission.name)
        archive.write(weights, weights.name)
    provenance = {
        "label": args.label,
        "ensemble": str(args.ensemble),
        "extra_members": [str(e) for e in args.extra_member],
        "method": ensemble["method"],
        "members": provenance_members,
        "input_contract": {"n_chans": 32, "n_times": 120, "n_outputs": 1536},
        "inference_transform": {
            "per_window_channel_normalization": {"unbiased": False, "std_floor": 1e-4},
            "leading_zero_mask_samples": 24,
            "training_ch_names": ch_names,
            "combination": "mean over members of member_output / member_scale",
        },
        "package_files": {"submission.py": sha256(submission), "weights.pt": sha256(weights)},
        "upload_zip": str(upload_zip),
        "upload_zip_sha256": sha256(upload_zip),
        "upload_zip_bytes": upload_zip.stat().st_size,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: provenance[k] for k in ("upload_zip", "upload_zip_sha256", "upload_zip_bytes")}, indent=2))


if __name__ == "__main__":
    main()
