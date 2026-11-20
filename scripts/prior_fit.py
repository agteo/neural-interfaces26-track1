"""PR-001: a small learned prior on saved per-window predictions (e.g. E11's), evaluated across participants.

The prior maps a raw prediction x to x + MLP(x) (residual, last layer zero-initialized, so it starts as the
identity, i.e. exactly the source predictions). Training data: windows of *seen* (training-split) images
only; the loss is the stock scoring (dot product with L2-normalized targets, unit scale) in a cross-entropy
over all seen-image targets (the full training gallery). Held-out images (val_held / test_held, incl. T200)
are never used for fitting or model selection.

Participant folds: the dev participants are split in two halves; the prior fitted on one half is applied to
the other half's windows, and vice versa, so every scored output comes from participants the prior never
saw (like the sealed test). Early stopping: 10% of seen images (all their windows) held out inside the
fitting half.

Writes <output>/predictions.npz (+ manifest copy, prior.json) for lg_heldout.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Prior(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, dim))
        else:
            self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def inv_norm_rank(out: torch.Tensor, targets: torch.Tensor, gallery: torch.Tensor) -> float:
    """Mean fraction of gallery images scored below the true one (1 = perfect), per window."""
    scores = out @ gallery.T
    true = (out * targets).sum(-1, keepdim=True)
    return float(1.0 - (scores > true).float().mean())


def fit_half(x, rows, gallery_seen, args, device, log):
    rng = np.random.default_rng(args.seed)
    images = np.unique(rows)
    val_images = set(rng.choice(images, size=max(1, len(images) // 10), replace=False).tolist())
    is_val = np.isin(rows, list(val_images))
    xt, rt = torch.from_numpy(x[~is_val]).to(device), torch.from_numpy(rows[~is_val]).to(device)
    xv, rv = torch.from_numpy(x[is_val]).to(device), torch.from_numpy(rows[is_val]).to(device)
    torch.manual_seed(args.seed)
    model = Prior(x.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_state, best_epoch = -1.0, None, 0
    with torch.no_grad():
        best = inv_norm_rank(xv, gallery_seen[rv], gallery_seen)
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    log.append({"epoch": 0, "val_invnr": best})
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(xt), device=device)
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            logits = model(xt[idx]) @ gallery_seen.T
            loss = F.cross_entropy(logits, rt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            val = inv_norm_rank(model(xv), gallery_seen[rv], gallery_seen)
        log.append({"epoch": epoch, "train_loss": total / len(order), "val_invnr": val})
        if val > best:
            best, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, best


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True, help="Artifact dir with per-window predictions.npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hidden", type=int, default=1024, help="0 = linear residual prior")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    data = np.load(a.source / "predictions.npz", allow_pickle=False)
    pred = data["pred"]  # float16, ~1 GB for E11; converted to float32 only per fold / per chunk
    image_index = data["image_index"].astype(np.int64)
    subject_index = data["subject_index"].astype(np.int64)
    gallery = data["gallery"].astype(np.float32)
    gallery_n = gallery / np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-12)
    manifest = json.loads((a.source / "source-split-manifest.json").read_text(encoding="utf-8"))
    train = {Path(x).name for x in manifest["split"]["train_images"]}
    seen_image = np.asarray([Path(x).name in train for x in data["gallery_paths"]])
    seen_ids = np.flatnonzero(seen_image)
    seen_row = -np.ones(len(gallery), dtype=np.int64)
    seen_row[seen_ids] = np.arange(len(seen_ids))
    seen_window = seen_image[image_index]
    device = torch.device(a.device)
    gallery_seen = torch.from_numpy(gallery_n[seen_ids]).to(device)

    subjects = np.unique(subject_index)
    halves = [subjects[: len(subjects) // 2], subjects[len(subjects) // 2:]]
    out = np.empty_like(pred)  # float16, filled fold by fold
    info = {"source": str(a.source), "args": {k: str(v) for k, v in vars(a).items()}, "folds": []}
    for fit_subjects, apply_subjects in (halves, halves[::-1]):
        fit_mask = np.isin(subject_index, fit_subjects) & seen_window
        log: list[dict] = []
        model, best_epoch, best = fit_half(pred[fit_mask].astype(np.float32), seen_row[image_index[fit_mask]],
                                           gallery_seen, a, device, log)
        apply_idx = np.flatnonzero(np.isin(subject_index, apply_subjects))
        with torch.no_grad():
            for i in range(0, len(apply_idx), 8192):
                chunk = apply_idx[i:i + 8192]
                out[chunk] = model(torch.from_numpy(pred[chunk].astype(np.float32)).to(device)).cpu().numpy().astype(np.float16)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        fold = {"fit_subjects": [str(data["subjects"][s]) for s in fit_subjects],
                "apply_subjects": [str(data["subjects"][s]) for s in apply_subjects],
                "fit_windows": int(fit_mask.sum()), "best_epoch": best_epoch, "best_val_invnr": best,
                "epoch0_val_invnr": log[0]["val_invnr"], "log": log}
        info["folds"].append(fold)
        print(json.dumps({k: v for k, v in fold.items() if k != "log"}), flush=True)

    a.output.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(out[::97].astype(np.float32)).all():
        raise RuntimeError("Non-finite prior outputs")
    np.savez(a.output / "predictions.npz", pred=out, image_index=data["image_index"],
             subject_index=data["subject_index"], subjects=data["subjects"], gallery=data["gallery"],
             gallery_paths=data["gallery_paths"], train_images=data["train_images"])
    shutil.copy(a.source / "source-split-manifest.json", a.output / "source-split-manifest.json")
    (a.output / "prior.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
