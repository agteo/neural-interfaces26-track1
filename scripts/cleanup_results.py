"""Free disk space in results/ after the track closed (2026-11-22). Dry run by default; --delete to remove.

Keeps:
  * checkpoints referenced by the uploaded / candidate packages (E11, E11-plus-NB115F3, NB-078, NB-082,
    NB-083, NB-085), plus the NB-079P Gifford pretraining checkpoint (base of the recipe);
  * predictions*.npz of E11's 11 member evaluations, results/ENS-002/E11 and the NB-115F evaluations;
  * every small file (json, yaml, logs, curves): scores and records stay re-readable.
Removes:
  * every other *.ckpt (per-epoch candidates, last/selected, failed directions' models);
  * every other predictions*.npz (rejected experiments, scratch ensembles, diagnostics).
Packages in submission/ hold their own weights and are untouched.

    python scripts/cleanup_results.py            # list what would go, with sizes
    python scripts/cleanup_results.py --delete
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
KEEP_PACKAGES = ["E11-ensemble-11xEEGNet", "E11-plus-NB115F3", "NB-078-seed34-chnames", "NB-082-seed34-wide",
                 "NB-083-seed34-wide-final", "NB-085-seed34-gifford-avg30-89"]
KEEP_CKPT_EXTRA = [RESULTS / "NB-079P" / "20261108T141832866830Z" / "runs" / "nb-079p-2432fc07bf0aa1476bcb"
                   / "final-training.ckpt"]


def norm(p: str | Path) -> str:
    return str(Path(p)).lower().replace("/", "\\")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()

    keep_ckpt = {norm(p) for p in KEEP_CKPT_EXTRA}
    for name in KEEP_PACKAGES:
        text = (REPO / "submission" / name / "provenance.json").read_text(encoding="utf-8")
        keep_ckpt |= {norm(json.loads(f'"{m}"')) for m in re.findall(r'"([^"]*?\.ckpt)"', text)}
    missing = [p for p in keep_ckpt if not Path(p).exists()]
    if missing:
        raise SystemExit(f"kept checkpoints missing, refusing to run: {missing}")

    e11 = RESULTS / "ENS-002" / "E11"
    keep_pred_dirs = [e11] + [REPO / m for m in json.loads((e11 / "ensemble.json").read_text(encoding="utf-8"))["models"]]
    keep_pred_dirs += sorted(RESULTS.glob("LG-NB-115F3[456]/2*"))
    keep_pred_dirs = [norm(d.resolve()) + "\\" for d in keep_pred_dirs]

    remove, kept, total = [], 0, 0
    for f in RESULTS.rglob("*"):
        if not f.is_file():
            continue
        key = norm(f.resolve())
        if f.suffix == ".ckpt":
            doomed = key not in keep_ckpt
        elif f.name.startswith("predictions") and f.suffix == ".npz":
            doomed = not any(key.startswith(d) for d in keep_pred_dirs)
        else:
            continue
        size = f.stat().st_size
        if doomed:
            remove.append((f, size)); total += size
        else:
            kept += size

    by_top: dict[str, int] = {}
    for f, size in remove:
        top = f.relative_to(RESULTS).parts[0]
        by_top[top] = by_top.get(top, 0) + size
    for top, size in sorted(by_top.items(), key=lambda x: -x[1]):
        print(f"{size / 2**30:7.2f} GB  {top}")
    print(f"remove {len(remove)} files, {total / 2**30:.1f} GB; keep {kept / 2**30:.1f} GB of checkpoints/predictions "
          f"({len(keep_ckpt)} checkpoints, {len(keep_pred_dirs)} prediction dirs)")
    if args.delete:
        for f, _ in remove:
            f.unlink()
        for d in sorted((p for p in RESULTS.rglob("candidates") if p.is_dir()), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
        print("deleted")


if __name__ == "__main__":
    main()
