"""PP-001: constant-shift post-processing of saved per-window predictions (no training).

out = normalize(pred) - beta * m, where m is the mean L2-normalized prediction over windows of
*seen* (training) images only, so m is a constant a submission wrapper could carry. Because the
scorer ranks by cosine against each gallery image, subtracting beta*m adds a per-image bias
-beta * m.g/|g| (a hubness correction when beta > 0, a pull toward central images when beta < 0).

Writes <output>/beta_<b>/predictions.npz (+ manifest copy) for lg_heldout.py, one beta at a time.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True, help="Artifact dir with per-window predictions.npz")
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    data = np.load(a.source / "predictions.npz", allow_pickle=False)
    pred = data["pred"].astype(np.float32)
    pred /= np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)

    manifest = json.loads((a.source / "source-split-manifest.json").read_text(encoding="utf-8"))
    train = {Path(x).name for x in manifest["split"]["train_images"]}
    seen_image = np.asarray([Path(x).name in train for x in data["gallery_paths"]])
    seen = seen_image[data["image_index"]]
    m = pred[seen].mean(0)
    pred -= np.float32(a.beta) * m

    out = a.output / f"beta_{a.beta:g}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "predictions.npz", pred=pred.astype(np.float16), image_index=data["image_index"],
             subject_index=data["subject_index"], subjects=data["subjects"], gallery=data["gallery"],
             gallery_paths=data["gallery_paths"], train_images=data["train_images"])
    shutil.copy(a.source / "source-split-manifest.json", out / "source-split-manifest.json")
    info = {"source": str(a.source), "beta": a.beta, "m_norm": float(np.linalg.norm(m)),
            "seen_windows": int(seen.sum()), "windows": int(len(seen))}
    (out / "shift.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
