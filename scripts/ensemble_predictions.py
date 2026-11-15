"""Prediction ensemble of saved large-gallery evaluations (no training).

Two modes; all inputs must come from ``large_gallery_eval.py`` runs on the same
participants and windows (row order, gallery and query indices are checked to
be identical).

* **query** (default, ENS-001): window predictions are averaged within each
  (participant, image) query and L2-normalized, as the scorer does; the
  ensemble query embedding is the mean of those unit vectors over models,
  written back to every window of the query.  ``lg_compare.py`` scores it
  unchanged, but ``lg_heldout.py`` cannot split it into repeat groups.

* **--per-window** (ENS-002): every window keeps its own prediction.  Each
  model's window predictions are divided by that model's mean window norm (one
  constant per model, so a single model's ``mean then normalize`` scoring is
  unchanged), then averaged over models window by window.  ``lg_heldout.py``
  scores the result like any model, including ``test_held_4rep``.  The
  held-out split must also be identical across models; it is checked and the
  first model's ``source-split-manifest.json`` is copied next to the output.

    python scripts/ensemble_predictions.py --per-window \\
        --model results/LG-091A/<stamp> --model results/LG-101/<stamp> \\
        --output results/ENS-002/079-101

Per-window mode needs about 3.5 GB of host memory (a float32 running sum of
all windows plus one model's float16 predictions).
"""

from __future__ import annotations

import argparse
import json
import shutil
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


def split_images(directory: Path) -> dict:
    split = json.loads((directory / "source-split-manifest.json").read_text(encoding="utf-8"))["split"]
    base = lambda p: str(p).replace("\\", "/").rsplit("/", 1)[-1]  # noqa: E731
    return {k: sorted(base(p) for p in split[k]) for k in ("train_images", "validation_images", "test_images")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, type=Path, help="large-gallery artifact directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-window", action="store_true", help="keep one prediction per window (for lg_heldout.py)")
    args = parser.parse_args()
    if len(args.model) < 2:
        raise SystemExit("need at least two models")
    if args.per_window:
        reference_split = split_images(args.model[0])
        for directory in args.model[1:]:
            if split_images(directory) != reference_split:
                raise SystemExit(f"{directory}: held-out split differs from {args.model[0]}")
    args.output.mkdir(parents=True)

    reference = np.load(args.model[0] / "predictions.npz", allow_pickle=False)
    meta = {k: reference[k] for k in reference.files if k != "pred"}
    n_windows, dim = reference["pred"].shape
    if args.per_window:
        total = np.zeros((n_windows, dim), dtype=np.float32)
    else:
        n_images = int(meta["image_index"].max()) + 1
        group_key = meta["subject_index"] * n_images + meta["image_index"]
        keys, group = np.unique(group_key, return_inverse=True)
        total = np.zeros((len(keys), dim), dtype=np.float32)
    scales = {}

    for directory in args.model:
        data = np.load(directory / "predictions.npz", allow_pickle=False)
        for key in CHECKED:
            if not np.array_equal(data[key], meta[key]):
                raise SystemExit(f"{directory}: {key} differs from {args.model[0]}")
        if not np.array_equal(data["gallery"], meta["gallery"]):
            raise SystemExit(f"{directory}: gallery differs from {args.model[0]}")
        pred = data["pred"]
        if pred.shape != (n_windows, dim):
            raise SystemExit(f"{directory}: predictions {pred.shape}, expected {(n_windows, dim)}")
        if args.per_window:
            norm_sum = 0.0
            for start in range(0, n_windows, CHUNK):
                norm_sum += float(np.linalg.norm(pred[start:start + CHUNK].astype(np.float32), axis=1).sum())
            scale = norm_sum / n_windows
            scales[str(directory)] = scale
            for start in range(0, n_windows, CHUNK):
                total[start:start + CHUNK] += pred[start:start + CHUNK].astype(np.float32) / scale
        else:
            total += query_embeddings(pred, group, len(keys))
        del pred, data
        print(f"added {directory}", flush=True)

    total /= len(args.model)
    if args.per_window:
        pred_out = total.astype(np.float16)
        del total
        shutil.copy2(args.model[0] / "source-split-manifest.json", args.output / "source-split-manifest.json")
        method = ("per-window mean over models of window predictions, each model divided by its mean window "
                  "norm; scored by averaging windows within a query, then L2 normalization")
    else:
        pred_out = total[group].astype(np.float16)
        method = "mean of per-model L2-normalized query embeddings (window predictions averaged within participant-image)"
    np.savez(args.output / "predictions.npz", pred=pred_out, **meta)
    (args.output / "ensemble.json").write_text(json.dumps({
        "method": method,
        "models": [str(m) for m in args.model],
        "per_window": args.per_window,
        "model_mean_window_norm": scales or None,
        "n_windows": int(n_windows),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({n_windows} windows)")


if __name__ == "__main__":
    main()
