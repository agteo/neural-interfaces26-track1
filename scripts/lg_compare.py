"""Compare large-gallery evaluations on shared queries, with a paired bootstrap.

Each model is a large-gallery artifact directory (``predictions.npz`` from
``large_gallery_eval.py``).  Scoring follows the sealed metric exactly as
``large_gallery_eval.score`` does: average the raw window predictions over
repeats within (participant, image), L2-normalize, rank against the
L2-normalized gallery, ties against us.

Added here:

* hit counts at Top-1, Top-5, Top-20 and Top-100 next to Top-1% and inverse
  normalized rank (more events per run, so lower relative noise);
* per-participant values;
* a paired bootstrap over the (participant, image) queries every model shares:
  the standard deviation of each metric, and for every model the difference
  from the reference with a 95% interval and the share of resamples above 0;
* whether the models rank in the same order on each metric;
* ``--query-images`` to restrict queries to an image list (the NB-090 ceiling
  diagnostic), and ``NAME=DIR@s1,s2`` to score a subset of the time shifts
  saved by ``large_gallery_eval.py --tta-shifts`` (``tta-pred-shifts.npy``).

The bootstrap resamples queries, so it measures sampling noise for these
participants and images.  It cannot see between-participant or between-cell
variation, which the per-participant rows hint at.

CPU is fine (about a minute per model); a GPU is used when present.

    python scripts/lg_compare.py --model NB-079avg=results/LG-086A/<stamp> \
        --model NB-087avg=results/LG-087/<stamp> --reference NB-079avg \
        --output results/LG-compare/<name>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TOPK = (1, 5, 20, 100)


def _ranks(queries: torch.Tensor, gallery: torch.Tensor, true_index: torch.Tensor, chunk: int = 2048) -> np.ndarray:
    out = np.empty(len(queries), dtype=np.int64)
    gallery_t = gallery.T.contiguous()
    for start in range(0, len(queries), chunk):
        scores = queries[start:start + chunk] @ gallery_t
        true = scores.gather(1, true_index[start:start + chunk, None])
        out[start:start + chunk] = (scores >= true).sum(dim=1).cpu().numpy() - 1
    return out


def load_model(spec: str, device: str) -> tuple[str, dict]:
    name, _, location = spec.partition("=")
    location, _, shift_text = location.partition("@")
    directory = Path(location)
    data = np.load(directory / "predictions.npz", allow_pickle=False)
    if shift_text:
        collection = json.loads((directory / "collection.json").read_text(encoding="utf-8"))
        available = collection.get("tta_shifts") or []
        shifts = [int(s) for s in shift_text.split(",")]
        missing = set(shifts) - set(available)
        if missing:
            raise SystemExit(f"{name}: shifts {sorted(missing)} not in {available}")
        stack = np.load(directory / "tta-pred-shifts.npy", mmap_mode="r")[:, : len(data["image_index"])]
        pred = np.zeros(stack.shape[1:], dtype=np.float32)
        for s in shifts:
            pred += stack[available.index(s)].astype(np.float32)
        pred /= len(shifts)
    else:
        pred = data["pred"].astype(np.float32)
    gallery_paths = data["gallery_paths"]
    subjects = data["subjects"]
    pred_t = torch.from_numpy(pred).to(device)
    image_index = torch.from_numpy(data["image_index"]).to(device)
    subject_index = torch.from_numpy(data["subject_index"]).to(device)
    key = subject_index * len(gallery_paths) + image_index
    unique_keys, inverse = torch.unique(key, return_inverse=True)
    sums = torch.zeros(len(unique_keys), pred_t.shape[1], device=device).index_add_(0, inverse, pred_t)
    counts = torch.zeros(len(unique_keys), device=device).index_add_(0, inverse, torch.ones(len(pred_t), device=device))
    agg = F.normalize(sums / counts[:, None], dim=-1)
    uk = unique_keys.cpu().numpy()
    return name, {
        "dir": str(directory),
        "shifts": shift_text or None,
        "gallery": data["gallery"],
        "gallery_paths": gallery_paths,
        "agg": agg,
        "query_subject": np.asarray([subjects[k // len(gallery_paths)] for k in uk]),
        "query_image": uk % len(gallery_paths),
    }


def metric_table(ranks: np.ndarray, n_candidates: int) -> dict[str, float]:
    top1pct = max(1, round(0.01 * n_candidates))
    out = {f"top{k}_hits": float((ranks < k).sum()) for k in TOPK}
    out["top1pct_hits"] = float((ranks < top1pct).sum())
    out["inv_norm_rank_mean"] = float((1.0 - ranks / (n_candidates - 1)).mean())
    out["median_rank"] = float(np.median(ranks) + 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="NAME=ARTIFACT_DIR or NAME=ARTIFACT_DIR@s1,s2,...")
    parser.add_argument("--reference", help="Model the differences are taken against (default: the first)")
    parser.add_argument("--subjects", nargs="*", help="Restrict to these participants (default: all shared)")
    parser.add_argument("--query-images", type=Path, help="JSON list of image paths; queries restricted to these images")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = dict(load_model(spec, device) for spec in args.model)
    names = list(models)
    reference = args.reference or names[0]
    if reference not in models:
        raise SystemExit(f"--reference {reference} is not a model")

    first = models[names[0]]
    gallery_paths = first["gallery_paths"]
    for name in names[1:]:
        other = models[name]
        if not np.array_equal(other["gallery_paths"], gallery_paths) or not np.allclose(other["gallery"], first["gallery"], atol=1e-5):
            raise SystemExit(f"{name}: gallery differs from {names[0]}")
    gallery = F.normalize(torch.from_numpy(first["gallery"]).to(device), dim=-1)
    n_candidates = len(gallery_paths)

    # Shared queries: (participant, image) pairs present for every model.
    def keys(m: dict) -> list[tuple[str, int]]:
        return list(zip(m["query_subject"].tolist(), m["query_image"].tolist()))

    shared = set(keys(first))
    for name in names[1:]:
        shared &= set(keys(models[name]))
    if args.subjects:
        shared = {k for k in shared if k[0] in set(args.subjects)}
    if args.query_images:
        allowed_paths = set(json.loads(args.query_images.read_text(encoding="utf-8")))
        allowed = {i for i, p in enumerate(gallery_paths.tolist()) if p in allowed_paths}
        if len(allowed) != len(allowed_paths):
            raise SystemExit(f"{len(allowed_paths) - len(allowed)} --query-images paths are not in the gallery")
        shared = {k for k in shared if k[1] in allowed}
    order = sorted(shared)
    if not order:
        raise SystemExit("no shared queries")
    print(f"{len(order)} shared queries; gallery {n_candidates}; device {device}", flush=True)

    ranks: dict[str, np.ndarray] = {}
    for name in names:
        m = models[name]
        position = {k: i for i, k in enumerate(keys(m))}
        rows = torch.tensor([position[k] for k in order], device=device)
        true = torch.tensor([k[1] for k in order], device=device)
        ranks[name] = _ranks(m["agg"][rows], gallery, true)
        print(f"  ranked {name}", flush=True)
    query_subject = np.asarray([k[0] for k in order])

    point = {name: metric_table(r, n_candidates) for name, r in ranks.items()}
    per_subject = {
        name: {s: metric_table(r[query_subject == s], n_candidates) for s in sorted(set(query_subject))}
        for name, r in ranks.items()
    }

    rng = np.random.default_rng(args.seed)
    metrics = list(point[reference])
    boot = {name: {m: np.empty(args.bootstrap) for m in metrics} for name in names}
    for b in range(args.bootstrap):
        sample = rng.integers(0, len(order), len(order))
        for name in names:
            table = metric_table(ranks[name][sample], n_candidates)
            for m in metrics:
                boot[name][m][b] = table[m]

    summary: dict = {}
    for name in names:
        summary[name] = {}
        for m in metrics:
            entry: dict = {"value": point[name][m], "bootstrap_sd": float(boot[name][m].std(ddof=1))}
            if name != reference:
                diff = boot[name][m] - boot[reference][m]
                entry.update({
                    "diff_vs_reference": point[name][m] - point[reference][m],
                    "diff_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                    "share_of_resamples_above_reference": float((diff > 0).mean()),
                })
            summary[name][m] = entry

    better_is_lower = {"median_rank"}
    rank_orders = {
        m: sorted(names, key=lambda n: point[n][m], reverse=m not in better_is_lower) for m in metrics
    }

    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "models": {n: {"dir": models[n]["dir"], "shifts": models[n]["shifts"]} for n in names},
        "reference": reference,
        "n_shared_queries": len(order),
        "participants": sorted(set(query_subject.tolist())),
        "n_candidates": n_candidates,
        "chance_hits": {f"top{k}": len(order) * k / n_candidates for k in TOPK},
        "query_images": str(args.query_images) if args.query_images else None,
        "query_images_sha256": hashlib.sha256(args.query_images.read_bytes()).hexdigest() if args.query_images else None,
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed, "unit": "subject-image query"},
        "summary": summary,
        "per_participant": per_subject,
        "rank_order_by_metric": rank_orders,
    }
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "ranks.npz", **{n: r for n, r in ranks.items()},
                        query_subject=query_subject, query_image=np.asarray([k[1] for k in order]))

    print(f"\nchance hits: " + ", ".join(f"Top-{k} {len(order) * k / n_candidates:.1f}" for k in TOPK))
    header = f"{'model':16s}" + "".join(f"{m:>22s}" for m in metrics)
    print(header)
    for name in names:
        cells = []
        for m in metrics:
            e = summary[name][m]
            value = f"{e['value']:.4f}" if m == "inv_norm_rank_mean" else f"{e['value']:.0f}"
            sd = f"{e['bootstrap_sd']:.4f}" if m == "inv_norm_rank_mean" else f"{e['bootstrap_sd']:.1f}"
            cells.append(f"{value} ±{sd}".rjust(22))
        print(f"{name:16s}" + "".join(cells))
    print(f"\ndifferences vs {reference} (95% bootstrap interval; share of resamples above):")
    for name in names:
        if name == reference:
            continue
        parts = []
        for m in metrics:
            e = summary[name][m]
            fmt = ".4f" if m == "inv_norm_rank_mean" else ".0f"
            lo, hi = e["diff_ci95"]
            parts.append(f"{m} {e['diff_vs_reference']:+{fmt}} [{lo:+{fmt}}, {hi:+{fmt}}] {e['share_of_resamples_above_reference']:.2f}")
        print(f"  {name}: " + "; ".join(parts))
    print("\nrank order by metric:")
    for m, ordered in rank_orders.items():
        print(f"  {m:20s} {' > '.join(ordered)}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
