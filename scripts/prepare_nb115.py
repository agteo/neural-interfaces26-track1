"""NB-115 step 0: split manifests that add the Xu2025 ``stim_test`` trials to training (CPU, no GPU).

No uploaded model has trained on the 200 public test images: the joint split
keeps only training participants x training images, so training participants'
presentations of the test images are discarded (``joint_holdout.py``,
``run_nb017.py`` build_manifest).  The competition FAQ allows training on
``stim_test`` (``competition-kit/.../scientific_faq_image.md``).  These 200
concepts are disjoint from the 1,654 training concepts.

Writes ``results/NB-115/prep/`` (git-ignored, deterministic):

* ``V-manifest.json``: validation run.  NB-079's cell-5 manifest plus one extra
  training cell: the 16 training participants x **T100a**, a seeded half of
  the 200 test images, capped at ``--cap`` presentations per participant and
  image.  ``test_images`` keeps all 200 so ``large_gallery_eval.py`` builds the
  same 16,740-image gallery and E11's members stay comparable window for window.
  Validation (/13, /20) and test (/11, /5) participants never see T100a.
* ``score-T100b/source-split-manifest.json``: scoring override for
  ``lg_heldout.py NAME=DIR@results/NB-115/prep/score-T100b``.  Its
  ``test_images`` is **T100b** only, so ``test_held_4rep`` and the
  ``_T200`` sets (here a 100-image gallery) measure images V never saw; T100a
  becomes "unlisted" and is excluded from every query set (it stays in the
  full gallery as a distractor).  Score E11 and the NB-079 average through the
  same override.
* ``F-manifest.json``: final members.  NB-085's 17-participant final manifest
  plus the 17 training participants x all 200 test images (same cap).
* ``audit.json``: hashes and event counts.  The launcher refuses mismatches.

    python scripts/prepare_nb115.py            # default cap 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_holdout import cap_repeats

REPO = Path(__file__).resolve().parents[1]
BCI = REPO.parent
XU_EVENTS = BCI / "cache/name=Xu2025Alljoined-b7782d64/cache/data/__exca_no_input__-3a94afcb.parquet"
NB079_MANIFEST = REPO / "results/NB-079/20261109T020014284494Z/split-manifest.json"
NB085_MANIFEST = REPO / "results/NB-085/20261110T053316545227Z/split-manifest.json"
E11_SCORING_MANIFEST = REPO / "results/ENS-002/E11/source-split-manifest.json"
HALF_SEED = 115


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_name(path: str) -> str:
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def counts_for(images: pd.DataFrame, split: dict, extra_subjects: list[str], extra_images: list[str], cap: int) -> dict:
    """Expected image-event counts, computed exactly as JointParticipantImageHoldout does."""
    train = images.subject.isin(split["train_subjects"]) & images.filepath.isin(split["train_images"])
    extra = images.subject.isin(extra_subjects) & images.filepath.isin(extra_images)
    extra &= cap_repeats(images, extra, cap)
    val = images.subject.isin(split["validation_subjects"]) & images.filepath.isin(split["validation_images"])
    test = images.subject.isin(split["test_subjects"]) & images.filepath.isin(split["test_images"])
    if ((train | extra) & val).any() or ((train | extra) & test).any() or (val & test).any():
        raise SystemExit("an event is assigned to two partitions")
    per_pair = images.loc[extra].groupby(["subject", "filepath"]).size()
    return {"train": int((train | extra).sum()), "val": int(val.sum()), "test": int(test.sum()),
            "base_train": int(train.sum()), "extra_train": int(extra.sum()),
            "extra_pairs": int(len(per_pair)), "extra_repeats_min": int(per_pair.min()),
            "extra_repeats_max": int(per_pair.max())}


def build(base: dict, extra_subjects: list[str], extra_images: list[str], cap: int, images: pd.DataFrame,
          purpose: str, final: bool, source: Path) -> dict:
    split = dict(base["split"])
    if set(extra_images) & (set(split["train_images"]) | set(split["validation_images"])):
        raise SystemExit("extra images overlap training or validation images")
    if set(extra_subjects) & (set(split["validation_subjects"]) | set(split["test_subjects"])):
        raise SystemExit("extra-cell participants include a validation or test participant")
    split["extra_train_cells"] = [{"subjects": sorted(extra_subjects), "images": sorted(extra_images),
                                   "max_events_per_subject_image": cap}]
    counts = counts_for(images, split, extra_subjects, extra_images, cap)
    if counts["base_train"] != base["audit"]["expected_image_events"]["train"] \
            or counts["val"] != base["audit"]["expected_image_events"]["val"] \
            or counts["test"] != base["audit"]["expected_image_events"]["test"]:
        raise SystemExit(f"base counts differ from {source}: {counts} vs {base['audit']['expected_image_events']}")
    return {
        "schema_version": 1,
        "purpose": purpose,
        "final_training": final,
        "sources": {"base_manifest": {"path": str(source), "sha256": sha256(source)},
                    "half_seed": HALF_SEED, "cap": cap, "xu2025_events_sha256": sha256(XU_EVENTS)},
        "split": split,
        "audit": {
            "expected_image_events": {k: counts[k] for k in ("train", "val", "test")},
            "extra": {k: v for k, v in counts.items() if k not in ("train", "val", "test")},
            "subjects": {"train": len(split["train_subjects"]), "val": len(split["validation_subjects"]),
                         "test": len(split["test_subjects"])},
            "images": {"train": len(split["train_images"]), "extra": len(extra_images),
                       "val": len(split["validation_images"]), "test": len(split["test_images"])},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "results" / "NB-115" / "prep")
    parser.add_argument("--cap", type=int, default=20, help="max presentations per (participant, test image) added")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    events = pd.read_parquet(XU_EVENTS)
    images = events.loc[(events["type"] == "Image") & events["label"].isin(["stim_train", "stim_test"])].copy()

    v_base = json.loads(NB079_MANIFEST.read_text(encoding="utf-8"))
    f_base = json.loads(NB085_MANIFEST.read_text(encoding="utf-8"))
    test_images = sorted(v_base["split"]["test_images"])
    if len(test_images) != 200 or sorted(f_base["split"]["test_images"]) != test_images:
        raise SystemExit("NB-079 and NB-085 manifests disagree on the 200 test images")
    if v_base["split"]["validation_images"] != f_base["split"]["validation_images"]:
        raise SystemExit("NB-079 and NB-085 manifests disagree on the validation gallery")
    order = np.random.default_rng(HALF_SEED).permutation(len(test_images))
    t100a = sorted(test_images[i] for i in order[:100])
    t100b = sorted(test_images[i] for i in order[100:])

    v = build(v_base, v_base["split"]["train_subjects"], t100a, args.cap, images,
              "NB-115 V: NB-079 cell 5 plus training participants x T100a (half the stim_test images)", False, NB079_MANIFEST)
    f = build(f_base, f_base["split"]["train_subjects"], test_images, args.cap, images,
              "NB-115 F: NB-085 final split plus training participants x all 200 stim_test images", True, NB085_MANIFEST)
    v_path, f_path = args.output / "V-manifest.json", args.output / "F-manifest.json"
    v_path.write_text(json.dumps(v, indent=2) + "\n", encoding="utf-8")
    f_path.write_text(json.dumps(f, indent=2) + "\n", encoding="utf-8")

    scoring = json.loads(E11_SCORING_MANIFEST.read_text(encoding="utf-8"))
    keep = {base_name(p) for p in t100b}
    scoring["split"]["test_images"] = [p for p in scoring["split"]["test_images"] if base_name(p) in keep]
    if len(scoring["split"]["test_images"]) != 100:
        raise SystemExit("could not map T100b onto the E11 scoring manifest")
    scoring["nb115_scoring_override"] = "test_images restricted to T100b; T100a deliberately unlisted"
    score_dir = args.output / "score-T100b"
    score_dir.mkdir(exist_ok=True)
    score_path = score_dir / "source-split-manifest.json"
    score_path.write_text(json.dumps(scoring, indent=2) + "\n", encoding="utf-8")

    (args.output / "T100a.json").write_text(json.dumps(t100a, indent=1) + "\n", encoding="utf-8")
    (args.output / "T100b.json").write_text(json.dumps(t100b, indent=1) + "\n", encoding="utf-8")
    audit = {"V_manifest_sha256": sha256(v_path), "F_manifest_sha256": sha256(f_path),
             "score_manifest_sha256": sha256(score_path), "cap": args.cap,
             "V_counts": v["audit"], "F_counts": f["audit"]}
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
