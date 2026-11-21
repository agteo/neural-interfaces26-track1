"""ENS-009 (final-day option 2): an E11 peer ensemble for the last sealed slot (no training).

Best-of-last-five means the last upload cannot lower the counted score, so a
candidate of E11's quality that makes *different* errors has option value.
E11 = 11 cell-5 EEGNets (ENS-002).  This script builds, from saved
large-gallery evaluations only:

* **E11b**: the cell-5 EEGNet evaluations *not* in E11 (NB-103..NB-113, see
  ``CANDIDATES``).  Disjoint from E11, so the least correlated peer.
* **E22**: E11 + E11b.

Each is a ``ensemble_predictions.py --per-window`` run, scored with
``lg_heldout.py`` against E11.  Members are filtered first: they must be
EEGNets evaluated with the shared input contract on exactly E11's windows
(same participants, image index and gallery) and the same held-out split.
Anything that fails is listed and dropped, never silently included.

Predeclared rule (fixed 2026-11-21, before any scoring): a candidate
qualifies if, on ``test_held_4rep_T200`` against E11,

  1. invNR difference >= -0.001, and
  2. the Top-5 difference's 95% interval upper end >= 0 (not clearly lower).

If both qualify, E11b is preferred (disjoint members, so less correlated
with E11); otherwise the qualifying one; otherwise none: do not upload an
option-2 package.

    python scripts/final_ensembles.py                 # build + score + verdict
    python scripts/final_ensembles.py --package       # also package the winner and replay-test it
    python scripts/final_ensembles.py --skip-build    # rescore existing results/ENS-009/*

Peak host memory is about 3.5 GB (one ensemble at a time).  On the low-RAM
GPU laptop do not run this while a training run is active.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
E11 = REPO / "results" / "ENS-002" / "E11"
OUT = REPO / "results" / "ENS-009"
COMPARE = REPO / "results" / "LG-compare" / "ENS-009"
# Cell-5 evaluations on /13 /20 /11 /5 not in E11, from experiments/configs/NB-1xx.md.
# A value of None means "newest results/<dir>/2* folder".
CANDIDATES = {
    "NB-103": ("LG-103", "20261117T092935738602Z"),
    "NB-104": ("LG-104", "20261118T132623591090Z"),
    "NB-105": ("LG-105", "20261118T150736055241Z"),
    "NB-106": ("LG-106", "20261118T184032371651Z"),
    "NB-107": ("LG-NB-107", None),
    "NB-108": ("LG-108", "20261118T201624833936Z"),
    "NB-109": ("LG-109", "20261118T214131773519Z"),
    "NB-110": ("LG-110", "20261118T230357649008Z"),
    "NB-111": ("LG-NB-111", "20261119T095230681324Z"),
    "NB-112": ("LG-NB-112", "20261119T121142214612Z"),
    "NB-113": ("LG-NB-113", "20261120T135837032113Z"),
}
CHECKED = ("image_index", "subject_index", "subjects", "gallery_paths")
SET = "test_held_4rep_T200"


def resolve(path: str | Path) -> Path:
    p = Path(str(path).replace("\\", "/"))
    return p if p.is_absolute() else REPO / p


def split_images(directory: Path) -> dict:
    split = json.loads((directory / "source-split-manifest.json").read_text(encoding="utf-8"))["split"]
    base = lambda p: str(p).replace("\\", "/").rsplit("/", 1)[-1]  # noqa: E731
    return {k: sorted(base(p) for p in split[k]) for k in ("train_images", "validation_images", "test_images")}


def run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=REPO, check=True)


def compatible(directory: Path, reference: dict, reference_split: dict) -> str | None:
    """None if ``directory`` can join a per-window ensemble with E11 and be packaged; else the reason."""
    if not (directory / "predictions.npz").is_file():
        return "no predictions.npz"
    collection_path = directory / "collection.json"
    if not collection_path.is_file():
        return "no collection.json"
    collection = json.loads(collection_path.read_text(encoding="utf-8"))
    if not (collection.get("per_window_channel_normalize") and collection.get("pre_stimulus_mask_samples") == 24
            and collection.get("channel_order") == "native"):
        return "different input contract"
    if collection.get("tta_shifts") not in (None, [0]):
        return "evaluated with TTA shifts"
    config = yaml.safe_load(Path(collection["source_runtime_config"]).read_text(encoding="utf-8"))
    if config["brain_model_config"]["name"] != "EEGNet":
        return f"not an EEGNet ({config['brain_model_config']['name']})"
    if split_images(directory) != reference_split:
        return "different held-out split"
    data = np.load(directory / "predictions.npz", allow_pickle=False)
    for key in CHECKED:
        if not np.array_equal(data[key], reference[key]):
            return f"{key} differs from E11 (different participants or windows)"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--package", action="store_true", help="package and replay-test the winner")
    args = parser.parse_args()

    e11_members = [resolve(m) for m in json.loads((E11 / "ensemble.json").read_text(encoding="utf-8"))["models"]]
    reference = np.load(e11_members[0] / "predictions.npz", allow_pickle=False)
    reference = {k: reference[k] for k in CHECKED}
    reference_split = split_images(e11_members[0])

    kept, dropped = {}, {}
    for name, (folder, stamp) in CANDIDATES.items():
        if stamp is None:
            found = sorted((REPO / "results" / folder).glob("2*"))
            directory = found[-1] if found else REPO / "results" / folder / "missing"
        else:
            directory = REPO / "results" / folder / stamp
        reason = compatible(directory, reference, reference_split) if directory.is_dir() else "directory missing"
        if reason:
            dropped[name] = f"{directory}: {reason}"
        else:
            kept[name] = directory
    print("E11b members:", ", ".join(kept) or "none")
    for name, reason in dropped.items():
        print(f"  dropped {name}: {reason}")
    if len(kept) < 4:
        raise SystemExit("fewer than 4 compatible E11b members; option 2 is not viable")

    builds = {"E11b": list(kept.values()), "E22": e11_members + list(kept.values())}
    if not args.skip_build:
        for label, members in builds.items():
            target = OUT / label
            if target.exists():
                raise SystemExit(f"{target} exists; use --skip-build to rescore or remove it")
            run(["scripts/ensemble_predictions.py", "--per-window", "--output", str(target),
                 *[a for m in members for a in ("--model", str(m))]])

    run(["scripts/lg_heldout.py", "--model", f"E11={E11}", "--model", f"E11b={OUT / 'E11b'}",
         "--model", f"E22={OUT / 'E22'}", "--pair", "E11b:E11", "--pair", "E22:E11", "--output", str(COMPARE)])
    report = json.loads((COMPARE / "heldout.json").read_text(encoding="utf-8"))

    verdicts = {}
    for label in builds:
        pair = report["pairs"][f"{label} - E11"][SET]
        inv, top5 = pair["inv_norm_rank"], pair["top5"]
        ok = inv["diff"] >= -0.001 and top5["ci95"][1] >= 0
        verdicts[label] = {"qualifies": ok, "invNR_diff": inv["diff"], "invNR_ci95": inv["ci95"],
                           "top5_diff": top5["diff"], "top5_ci95": top5["ci95"],
                           "full_invNR_diff": report["pairs"][f"{label} - E11"]["test_held_4rep"]["inv_norm_rank"]["diff"]}
    winner = "E11b" if verdicts["E11b"]["qualifies"] else "E22" if verdicts["E22"]["qualifies"] else None
    summary = {"rule": "T200 invNR diff >= -0.001 and T200 Top-5 CI upper >= 0 vs E11; prefer E11b",
               "members_E11b": {k: str(v) for k, v in kept.items()}, "dropped": dropped,
               "verdicts": verdicts, "winner": winner}
    (COMPARE / "verdict.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["verdicts"], indent=2))
    print(f"WINNER: {winner}")

    if args.package and winner:
        label = f"ENS-009-{winner}"
        package = REPO / "submission" / label
        run(["scripts/package_ensemble_submission.py", "--ensemble", str(OUT / winner), "--label", label,
             "--output", str(package)])
        run(["scripts/replay_package_direct.py", str(REPO / "submission" / f"{label}.zip")])


if __name__ == "__main__":
    main()
