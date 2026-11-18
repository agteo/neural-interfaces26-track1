"""Score large-gallery predictions separately for training images and held-out images.

``large_gallery_eval.py`` queries every image the evaluated participants saw:
16,340 images the model trained on (through other participants) and 400 it
never saw.  The sealed set has new participants AND new images, so only the
400 held-out images resemble it.  This script re-scores saved
``predictions.npz`` files (no model, no EEG) on these query sets, always
ranked against the full gallery:

* ``seen``              training images, all repeats (about 4)
* ``val_held``          the 200 held-out validation images, all repeats (about 4)
* ``test_held_allrep``  the 200 held-out test images, all repeats (about 81)
* ``test_held_4rep``    the same 200 images, as disjoint groups of 4 repeats
                        (about 20 pseudo-queries per participant and image),
                        comparable with ``seen`` -- the main decision metric
* ``test_held_1rep``    the same 200 images, single trials
* ``test_held_4rep_T200`` / ``test_held_allrep_T200``  the same queries ranked
                        against the 200 held-out test images only.  The
                        sealed gallery holds no training images (its target
                        images are absent from all public data), so these are
                        the closer analogue; invNR is normalized by 199.

Which images are held out is read from each artifact's own
``source-split-manifest.json`` (``NAME=DIR@MANIFEST_DIR`` overrides it).

Paired differences (``--pair NEW:REF``) use a bootstrap that resamples
IMAGES, not queries, because the pseudo-queries of one image are correlated.
With 200 held-out images the 95% interval on a ``test_held_4rep`` Top-100
difference is about +-10% and on inverse normalized rank about +-0.003.

    python scripts/lg_heldout.py --model A=results/LG-091A/<stamp> \
        --model B=results/LG-094/<stamp> --pair B:A \
        --output results/LG-compare/HO-<name>

A GPU is used when present; CPU works (a few minutes per model).  Peak host
memory is about 3 GB per model (one model is loaded at a time).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SETS = ("seen", "val_held", "test_held_allrep", "test_held_4rep", "test_held_1rep",
        "test_held_4rep_T200", "test_held_allrep_T200")
TOPK = (5, 20, 100)
GROUP = 4  # repeats per pseudo-query


def _ranks(queries: torch.Tensor, gallery: torch.Tensor, true_index: torch.Tensor, chunk: int = 2048) -> np.ndarray:
    out = np.empty(len(queries), dtype=np.int64)
    gallery_t = gallery.T.contiguous()
    for start in range(0, len(queries), chunk):
        scores = queries[start:start + chunk] @ gallery_t
        true = scores.gather(1, true_index[start:start + chunk, None])
        out[start:start + chunk] = (scores >= true).sum(dim=1).cpu().numpy() - 1  # ties against us
    return out


def _aggregate(pred: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean of raw predictions per key, then L2 normalization (the sealed scorer's order)."""
    unique, inverse = torch.unique(key, return_inverse=True)
    sums = torch.zeros(len(unique), pred.shape[1], device=pred.device).index_add_(0, inverse, pred)
    counts = torch.zeros(len(unique), device=pred.device).index_add_(0, inverse, torch.ones(len(pred), device=pred.device))
    return unique, F.normalize(sums / counts[:, None], dim=-1), counts


def _basename(path: object) -> str:
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def _join(*parts: np.ndarray) -> np.ndarray:
    out = parts[0].astype(str)
    for part in parts[1:]:
        out = np.char.add(np.char.add(out, "|"), part.astype(str))
    return out


def load(spec: str, device: str) -> tuple[str, dict]:
    name, _, location = spec.partition("=")
    location, _, manifest_dir = location.partition("@")
    directory = Path(location)
    data = np.load(directory / "predictions.npz", allow_pickle=False)
    if "pred" not in data.files or data["pred"].shape[0] != data["image_index"].shape[0]:
        raise SystemExit(f"{name}: needs per-window predictions (not an ensemble/aggregated file)")
    manifest = json.loads((Path(manifest_dir or location) / "source-split-manifest.json").read_text(encoding="utf-8"))
    split = manifest["split"]
    names = np.asarray([_basename(p) for p in data["gallery_paths"]])
    train = {_basename(p) for p in split["train_images"]}
    test = {_basename(p) for p in split["test_images"]}
    val = {_basename(p) for p in split["validation_images"]}
    group = np.asarray([0 if n in train else 2 if n in test else 1 if n in val else 3 for n in names])
    n_gallery = len(names)
    subjects = np.asarray([str(s) for s in data["subjects"]])

    gallery = F.normalize(torch.from_numpy(data["gallery"].astype(np.float32)).to(device), dim=-1)
    pred = torch.from_numpy(data["pred"].astype(np.float32)).to(device)
    image = torch.from_numpy(data["image_index"].astype(np.int64)).to(device)
    subject = torch.from_numpy(data["subject_index"].astype(np.int64)).to(device)
    key = subject * n_gallery + image
    group_t = torch.from_numpy(group).to(device)
    sets: dict[str, dict] = {}

    # Every (participant, image) query with all its repeats.
    unique, query, counts = _aggregate(pred, key)
    rank = _ranks(query, gallery, unique % n_gallery)
    unique_np = unique.cpu().numpy()
    q_subject, q_image = subjects[unique_np // n_gallery], names[unique_np % n_gallery]
    q_group = group[unique_np % n_gallery]
    repeats = counts.cpu().numpy()
    for code, label in ((0, "seen"), (1, "val_held"), (2, "test_held_allrep")):
        mask = q_group == code
        sets[label] = {"rank": rank[mask], "id": _join(q_subject[mask], q_image[mask]), "image": q_image[mask],
                       "mean_repeats": float(repeats[mask].mean()) if mask.any() else 0.0}

    # Held-out test images: disjoint groups of GROUP repeats, and single trials.
    index = torch.nonzero(group_t[image] == 2).squeeze(1)
    if len(index):
        k = key[index]
        order = torch.argsort(k, stable=True)
        index, k = index[order], k[order]
        position_all = torch.arange(len(k), device=device)
        first = torch.ones_like(k, dtype=torch.bool)
        first[1:] = k[1:] != k[:-1]
        start = torch.cummax(torch.where(first, position_all, torch.zeros_like(position_all)), 0).values
        position = position_all - start  # order of the window within its (participant, image)
        _, inverse, group_counts = torch.unique(k, return_inverse=True, return_counts=True)
        size = group_counts[inverse]
        chunk = position // GROUP
        keep = chunk < size // GROUP
        if int(chunk[keep].max()) >= 4096:
            raise SystemExit(f"{name}: more than {4096 * GROUP} repeats of one image")
        unique_p, query_p, _ = _aggregate(pred[index[keep]], k[keep] * 4096 + chunk[keep])
        rank_p = _ranks(query_p, gallery, (unique_p // 4096) % n_gallery)
        up = unique_p.cpu().numpy()
        p_subject, p_image = subjects[(up // 4096) // n_gallery], names[(up // 4096) % n_gallery]
        sets["test_held_4rep"] = {"rank": rank_p, "id": _join(p_subject, p_image, up % 4096), "image": p_image,
                                  "mean_repeats": float(GROUP)}
        # T200: the same queries ranked against the held-out test images only.
        # The sealed gallery holds no training images (its target images are
        # absent from all public data), so this is the closer analogue.
        test_cols = torch.nonzero(group_t == 2).squeeze(1)
        to_sub = torch.full((n_gallery,), -1, dtype=torch.long, device=device)
        to_sub[test_cols] = torch.arange(len(test_cols), device=device)
        gallery_t200 = gallery[test_cols]
        sets["test_held_4rep_T200"] = {**sets["test_held_4rep"], "n_gallery": int(len(test_cols)),
                                       "rank": _ranks(query_p, gallery_t200, to_sub[(unique_p // 4096) % n_gallery])}
        allrep = torch.from_numpy(q_group == 2).to(device)
        sets["test_held_allrep_T200"] = {**sets["test_held_allrep"], "n_gallery": int(len(test_cols)),
                                         "rank": _ranks(query[allrep], gallery_t200, to_sub[unique[allrep] % n_gallery])}
        rank_s = _ranks(F.normalize(pred[index], dim=-1), gallery, k % n_gallery)
        ks = k.cpu().numpy()
        s_subject, s_image = subjects[ks // n_gallery], names[ks % n_gallery]
        sets["test_held_1rep"] = {"rank": rank_s, "id": _join(s_subject, s_image, position.cpu().numpy()),
                                  "image": s_image, "mean_repeats": 1.0}
    del pred, gallery
    if device == "cuda":
        torch.cuda.empty_cache()
    return name, {"dir": str(directory), "n_gallery": n_gallery, "subjects": subjects.tolist(), "sets": sets,
                  "held_out_images": {"validation": int((group == 1).sum()), "test": int((group == 2).sum()),
                                      "train": int((group == 0).sum()), "unlisted": int((group == 3).sum())}}


def summary(entry: dict, n_gallery: int, bootstrap: int, rng: np.random.Generator) -> dict:
    rank, image = entry["rank"], entry["image"]
    n_gallery = entry.get("n_gallery", n_gallery)
    out: dict = {"queries": int(len(rank)), "images": int(len(np.unique(image))), "mean_repeats": entry["mean_repeats"]}
    if not len(rank):
        return out
    _, inverse = np.unique(image, return_inverse=True)
    n_per = np.bincount(inverse).astype(float)
    samples = rng.integers(0, len(n_per), (bootstrap, len(n_per))) if bootstrap and len(n_per) <= 1000 else None
    for k in TOPK:
        hits = (rank < k)
        out[f"top{k}_hits"] = int(hits.sum())
        lift = float(hits.mean() / (k / n_gallery))
        out[f"top{k}_x_chance"] = round(lift, 2)
        if samples is not None:
            per = np.bincount(inverse, weights=hits.astype(float))
            boot = per[samples].sum(1) / n_per[samples].sum(1) / (k / n_gallery)
            out[f"top{k}_x_chance_ci95"] = [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)]
    out["inv_norm_rank"] = round(float((1.0 - rank / (n_gallery - 1)).mean()), 4)
    out["median_rank"] = float(np.median(rank) + 1)
    return out


def paired(new: dict, ref: dict, n_gallery: int, bootstrap: int, rng: np.random.Generator) -> dict:
    n_gallery = new.get("n_gallery", n_gallery)
    common, i_new, i_ref = np.intersect1d(new["id"], ref["id"], return_indices=True)
    out: dict = {"shared_queries": int(len(common))}
    if not len(common):
        return out
    r_new, r_ref, image = new["rank"][i_new], ref["rank"][i_ref], new["image"][i_new]
    _, inverse = np.unique(image, return_inverse=True)
    n_per = np.bincount(inverse).astype(float)
    out["images"] = int(len(n_per))
    samples = rng.integers(0, len(n_per), (bootstrap, len(n_per)))
    for k in TOPK:
        a = np.bincount(inverse, weights=(r_new < k).astype(float))
        b = np.bincount(inverse, weights=(r_ref < k).astype(float))
        boot = a[samples].sum(1) - b[samples].sum(1)
        out[f"top{k}"] = {"ref": int(b.sum()), "new": int(a.sum()), "diff": int(a.sum() - b.sum()),
                          "ci95": [int(np.percentile(boot, 2.5)), int(np.percentile(boot, 97.5))]}
    a = np.bincount(inverse, weights=1.0 - r_new / (n_gallery - 1))
    b = np.bincount(inverse, weights=1.0 - r_ref / (n_gallery - 1))
    boot = (a[samples].sum(1) - b[samples].sum(1)) / n_per[samples].sum(1)
    out["inv_norm_rank"] = {"ref": round(float(b.sum() / n_per.sum()), 4), "new": round(float(a.sum() / n_per.sum()), 4),
                            "diff": round(float((a.sum() - b.sum()) / n_per.sum()), 4),
                            "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="NAME=ARTIFACT_DIR or NAME=ARTIFACT_DIR@MANIFEST_DIR")
    parser.add_argument("--pair", action="append", default=[], help="NEW:REF, paired difference on shared queries")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Image resamples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    models: dict[str, dict] = {}
    report: dict = {"models": {}, "pairs": {}, "bootstrap": args.bootstrap, "resampled_unit": "image", "pseudo_query_repeats": GROUP}
    for spec in args.model:
        name, model = load(spec, device)
        models[name] = model
        rows = {label: summary(model["sets"][label], model["n_gallery"], args.bootstrap, rng)
                for label in SETS if label in model["sets"]}
        report["models"][name] = {"dir": model["dir"], "subjects": model["subjects"],
                                  "held_out_images": model["held_out_images"], "sets": rows}
        print(f"\n{name}  ({len(model['subjects'])} participants; images {model['held_out_images']})")
        print(f"  {'set':<18}{'queries':>8}{'reps':>6}{'Top-5':>7}{'x':>7}{'Top-100':>9}{'x':>7}  {'95% (Top-100 x)':<16}{'invNR':>8}")
        for label, row in rows.items():
            if row["queries"]:
                ci = row.get("top100_x_chance_ci95")
                print(f"  {label:<18}{row['queries']:>8}{row['mean_repeats']:>6.1f}{row['top5_hits']:>7}{row['top5_x_chance']:>7.1f}"
                      f"{row['top100_hits']:>9}{row['top100_x_chance']:>7.2f}  {str(ci) if ci else '':<16}{row['inv_norm_rank']:>8.4f}")
    for text in args.pair:
        new, _, ref = text.partition(":")
        if new not in models or ref not in models:
            raise SystemExit(f"--pair {text}: unknown model name")
        result = {label: paired(models[new]["sets"][label], models[ref]["sets"][label], models[new]["n_gallery"], args.bootstrap, rng)
                  for label in SETS if label in models[new]["sets"] and label in models[ref]["sets"]}
        report["pairs"][f"{new} - {ref}"] = result
        print(f"\n{new} - {ref}  (difference [95%], images resampled)")
        for label, row in result.items():
            if row.get("shared_queries"):
                cells = [f"Top-{k} {row[f'top{k}']['ref']}->{row[f'top{k}']['new']} ({row[f'top{k}']['diff']:+d} {row[f'top{k}']['ci95']})" for k in TOPK]
                inv = row["inv_norm_rank"]
                cells.append(f"invNR {inv['ref']}->{inv['new']} ({inv['diff']:+.4f} {inv['ci95']})")
                print(f"  {label:<18} n={row['shared_queries']:<6} " + " | ".join(cells))
    (args.output / "heldout.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {args.output / 'heldout.json'}")


if __name__ == "__main__":
    main()
