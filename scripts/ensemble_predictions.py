"""Prediction ensemble of saved large-gallery evaluations (no training, no GPU).

For each model, window predictions are averaged within each (participant,
image) query and L2-normalized, exactly as the scorer does. The ensemble
query embedding is the mean of those unit vectors over models. It is written
back as a ``predictions.npz`` in which every window of a query carries that
query's ensemble embedding, so ``lg_compare.py`` (which averages windows
within a query and normalizes) scores the ensemble unchanged.

All inputs must come from ``large_gallery_eval.py`` runs on the same
participants and windows; row order, gallery and query indices are checked
to be identical.

    python scripts/ensemble_predictions.py --model results/LG-092/<stamp> \
        --model results/LG-094/<stamp> --output results/ENS-001/092-094
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CHUNK = 32768
CHECKED = ("image_index", "subject_index", "subjects", "gallery_paths", "train_images")


def query_embeddings(pred: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    sums = np.zeros((n_groups, pred.shape[1]), dtype=np.float32)
    for start in range(0, len(pred), CHUNK):
        np.add.at(sums, group[start:start + CHUNK], pred[start:start + CHUNK].astype(np.float32))
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    return sums / np.maximum(norms, 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, type=Path, help="large-gallery artifact directory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if len(args.model) < 2:
        raise SystemExit("need at least two models")
    args.output.mkdir(parents=True)

    reference = np.load(args.model[0] / "predictions.npz", allow_pickle=False)
    meta = {k: reference[k] for k in reference.files if k != "pred"}
    n_images = int(meta["image_index"].max()) + 1
    group_key = meta["subject_index"] * n_images + meta["image_index"]
    keys, group = np.unique(group_key, return_inverse=True)
    total = np.zeros((len(keys), reference["pred"].shape[1]), dtype=np.float32)

    for directory in args.model:
        data = np.load(directory / "predictions.npz", allow_pickle=False)
        for key in CHECKED:
            if not np.array_equal(data[key], meta[key]):
                raise SystemExit(f"{directory}: {key} differs from {args.model[0]}")
        if not np.array_equal(data["gallery"], meta["gallery"]):
            raise SystemExit(f"{directory}: gallery differs from {args.model[0]}")
        total += query_embeddings(data["pred"], group, len(keys))
        print(f"added {directory}", flush=True)

    total /= len(args.model)
    pred = total[group].astype(np.float16)
    np.savez(args.output / "predictions.npz", pred=pred, **meta)
    (args.output / "ensemble.json").write_text(json.dumps({
        "method": "mean of per-model L2-normalized query embeddings (window predictions averaged within participant-image)",
        "models": [str(m) for m in args.model],
        "n_queries": int(len(keys)),
        "n_windows": int(len(group)),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(keys)} queries)")


if __name__ == "__main__":
    main()
