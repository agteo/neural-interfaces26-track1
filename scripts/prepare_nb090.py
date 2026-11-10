"""NB-090 step 0: the within-participant ceiling diagnostic split (CPU).

NB-079's cell 5 with one change: the two validation participants
(``Xu2025Alljoined/13``, ``/20``) also train, on a random half ("half A") of
the 16,340 cell-5 training images.  Everything else is NB-079's manifest:
the 16 training participants keep every training image, the 200 validation
images and the 200 test images stay held out for everyone.

The large-gallery evaluation then scores /13 and /20 only on images they did
not train on: half B, the 200 validation images and the 200 test images
(8,570 images per participant, still ranked against all 16,740).  The same
queries are scored for the NB-079 average from LG-086A, so the difference is
what seeing these participants' own data (on other images) is worth.  This is
a diagnostic, never an upload candidate.

Writes ``results/NB-090/prep/`` (git-ignored, deterministic):
``ceiling-manifest.json``, ``query-images.json`` and ``audit.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
BCI = REPO.parent
XU_EVENTS = BCI / "cache/name=Xu2025Alljoined-b7782d64/cache/data/__exca_no_input__-3a94afcb.parquet"
NB079_MANIFEST = REPO / "results/NB-079/20261109T020014284494Z/split-manifest.json"
NB076_MANIFEST = REPO / "results/NB-076/20261105T064247187243Z/split-manifest.json"
HALF_SEED = 90


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "results" / "NB-090" / "prep")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    base = json.loads(NB079_MANIFEST.read_text(encoding="utf-8"))
    if base["split"] != json.loads(NB076_MANIFEST.read_text(encoding="utf-8"))["split"]:
        raise SystemExit("NB-079 manifest is not cell 5 (differs from NB-076)")
    split = base["split"]
    train_images = sorted(split["train_images"])
    rng = np.random.default_rng(HALF_SEED)
    order = rng.permutation(len(train_images))
    half_a = sorted(train_images[i] for i in order[: len(train_images) // 2])
    half_b = sorted(train_images[i] for i in order[len(train_images) // 2:])
    held_out = set(split["validation_images"]) | set(split["test_images"])
    if set(half_a) & held_out or set(half_a) & set(half_b):
        raise SystemExit("half A overlaps half B or a held-out image")

    new_split = dict(split)
    new_split["extra_train_cells"] = [{"subjects": sorted(split["validation_subjects"]), "images": half_a}]

    events = pd.read_parquet(XU_EVENTS)
    images = events.loc[(events["type"] == "Image") & events["label"].isin(["stim_train", "stim_test"]),
                        ["subject", "filepath"]]
    train = images.subject.isin(split["train_subjects"]) & images.filepath.isin(split["train_images"])
    extra = images.subject.isin(split["validation_subjects"]) & images.filepath.isin(half_a)
    val = images.subject.isin(split["validation_subjects"]) & images.filepath.isin(split["validation_images"])
    test = images.subject.isin(split["test_subjects"]) & images.filepath.isin(split["test_images"])
    if (extra & (val | test)).any():
        raise SystemExit("an extra training event is also a validation or test event")
    counts = {"train": int((train | extra).sum()), "val": int(val.sum()), "test": int(test.sum())}
    expected = base["audit"]["expected_image_events"]
    if int(train.sum()) != expected["train"] or counts["val"] != expected["val"] or counts["test"] != expected["test"]:
        raise SystemExit("base cell counts differ from NB-079")

    manifest = {
        "schema_version": 1,
        "purpose": "NB-090 within-participant ceiling diagnostic: NB-079 cell 5 plus validation participants x half A of the training images",
        "final_training": False,
        "diagnostic_only": True,
        "sources": {"base_manifest": {"path": str(NB079_MANIFEST), "sha256": sha256(NB079_MANIFEST)},
                    "half_seed": HALF_SEED, "xu2025_events_sha256": sha256(XU_EVENTS)},
        "split": new_split,
        "audit": {
            "expected_image_events": counts,
            "extra_train_events": int(extra.sum()),
            "subjects": {"train": len(split["train_subjects"]) + len(split["validation_subjects"]),
                         "val": len(split["validation_subjects"]), "test": len(split["test_subjects"])},
            "images": {"train": len(train_images), "half_a": len(half_a), "half_b": len(half_b),
                       "val": len(split["validation_images"]), "test": len(split["test_images"])},
        },
    }
    manifest_path = args.output / "ceiling-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    query_images = sorted(set(half_b) | held_out)
    query_path = args.output / "query-images.json"
    query_path.write_text(json.dumps(query_images, indent=1) + "\n", encoding="utf-8")
    audit = {
        "manifest_sha256": sha256(manifest_path),
        "query_images_sha256": sha256(query_path),
        "counts": counts,
        "extra_train_events": int(extra.sum()),
        "n_query_images": len(query_images),
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
