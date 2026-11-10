"""NB-087 step 0: joint Xu2025 + Gifford2022Large split manifest and source config.

CPU only.  Writes ``results/NB-087/prep/`` (git-ignored, deterministic):

* ``joint-manifest.json``: the NB-079 cell-5 Xu2025 split (asserted equal to
  NB-076) with the NB-079P Gifford training cell added to the training
  partition.  Training = 16 Xu2025 participants x Xu2025 training images
  plus 10 Gifford participants x Gifford training images (both minus the 200
  cell-5 validation images; the 200 public test images are never trained on).
  Validation and test are the Xu2025 cells, unchanged from NB-079, so the
  batch-rank proxy and LG evaluation are directly comparable.
* ``joint-source-config.yaml``: the NB-068 Xu2025 config whose study is a
  ``ConcatStudies`` of the Xu2025 chain (source + stimulus filter) and the
  Gifford source.  The EEG picks are the 32 Xu2025 electrodes by name in
  Xu2025 order (for Xu2025 this is its full montage in native order).  The
  neuro cache root is ``~/nbc`` to stay under Windows MAX_PATH.  All other
  preprocessing is unchanged.
* ``audit.json``: counts, hashes and the leakage checks.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
BCI = REPO.parent
XU_EVENTS = BCI / "cache/name=Xu2025Alljoined-b7782d64/cache/data/__exca_no_input__-3a94afcb.parquet"
GIFFORD_EVENTS = BCI / "cache/name=Gifford2022Large-ff196fd9/cache/data/__exca_no_input__-3a94afcb.parquet"
NB079_MANIFEST = REPO / "results/NB-079/20261109T020014284494Z/split-manifest.json"
NB076_MANIFEST = REPO / "results/NB-076/20261105T064247187243Z/split-manifest.json"
GIFFORD_PREP = REPO / "results/NB-079P/prep"
NB068_SOURCE_CONFIG = REPO / "results/NB-068/20261030T131918217646Z/runs/nb-068-1195a7bdf460ddacf8b8/config.yaml"
CHANNELS = REPO / "results/gallery/xu2025-channels.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xu_index(path: str) -> int:
    return int(Path(path.replace("\\", "/")).stem)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "results" / "NB-087" / "prep")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    xu = json.loads(NB079_MANIFEST.read_text(encoding="utf-8"))
    if xu["split"] != json.loads(NB076_MANIFEST.read_text(encoding="utf-8"))["split"]:
        raise SystemExit("NB-079 manifest is not cell 5 (differs from NB-076)")
    gifford = json.loads((GIFFORD_PREP / "split-manifest.json").read_text(encoding="utf-8"))
    gifford_audit = json.loads((GIFFORD_PREP / "audit.json").read_text(encoding="utf-8"))
    if sha256(GIFFORD_PREP / "split-manifest.json") != gifford_audit["manifest_sha256"]:
        raise SystemExit("Gifford prep manifest does not match its audit; rerun prepare_nb079.py")
    xs, gs = xu["split"], gifford["split"]

    # Leakage: no Gifford training image may be a Xu2025 validation or test image.
    meta = np.load(BCI / "data/Gifford2022Large/download/image_metadata.npy", allow_pickle=True).item()
    keys = ([(c, f) for c, f in zip(meta["train_img_concepts"], meta["train_img_files"])]
            + [(c, f) for c, f in zip(meta["test_img_concepts"], meta["test_img_files"])])
    gifford_meta_index = {key: i for i, key in enumerate(keys)}

    def gifford_index(path: str) -> int:
        parts = path.replace("\\", "/").split("/")
        return gifford_meta_index[(parts[-2], parts[-1])]

    held_out = {xu_index(p) for p in xs["validation_images"]} | {xu_index(p) for p in xs["test_images"]}
    gifford_train_index = {gifford_index(p) for p in gs["train_images"]}
    leaked = gifford_train_index & held_out
    if leaked:
        raise SystemExit(f"{len(leaked)} Xu2025 held-out images are in the Gifford training cell")
    if set(xs["train_subjects"]) & set(gs["train_subjects"]):
        raise SystemExit("participant name collision between studies")

    split = {
        "train_subjects": sorted(xs["train_subjects"]) + sorted(gs["train_subjects"], key=lambda s: int(s.rsplit("/", 1)[1])),
        "validation_subjects": xs["validation_subjects"],
        "test_subjects": xs["test_subjects"],
        "train_images": sorted(xs["train_images"]) + sorted(gs["train_images"]),
        "validation_images": xs["validation_images"],
        "test_images": xs["test_images"],
    }

    # Expected event counts on the combined table, recomputed (not summed) as a check.
    events = pd.concat([pd.read_parquet(XU_EVENTS), pd.read_parquet(GIFFORD_EVENTS)], ignore_index=True)
    images = events.loc[events["type"] == "Image", ["subject", "filepath", "label", "study"]]
    xu_kept = (images["study"] != "Xu2025Alljoined") | images["label"].isin(["stim_train", "stim_test"])
    images = images.loc[xu_kept]
    masks = {
        "train": images.subject.isin(split["train_subjects"]) & images.filepath.isin(split["train_images"]),
        "val": images.subject.isin(split["validation_subjects"]) & images.filepath.isin(split["validation_images"]),
        "test": images.subject.isin(split["test_subjects"]) & images.filepath.isin(split["test_images"]),
    }
    counts = {k: int(v.sum()) for k, v in masks.items()}
    per_study = {k: images.loc[v, "study"].value_counts().to_dict() for k, v in masks.items()}
    if counts["train"] != xu["audit"]["expected_image_events"]["train"] + gifford["audit"]["expected_image_events"]["train"]:
        raise SystemExit(f"training count {counts['train']} is not the sum of the two cells")
    for name in ("val", "test"):
        if counts[name] != xu["audit"]["expected_image_events"][name]:
            raise SystemExit(f"{name} count differs from NB-079")

    manifest = {
        "schema_version": 1,
        "purpose": "NB-087: joint Xu2025 cell-5 + Gifford2022Large training; Xu2025 validation/test unchanged",
        "final_training": False,
        "sources": {
            "xu2025_cell_manifest": {"path": str(NB079_MANIFEST), "sha256": sha256(NB079_MANIFEST)},
            "gifford_manifest": {"path": str(GIFFORD_PREP / "split-manifest.json"), "sha256": sha256(GIFFORD_PREP / "split-manifest.json")},
            "xu2025_events_sha256": sha256(XU_EVENTS),
            "gifford_events_sha256": sha256(GIFFORD_EVENTS),
        },
        "split": split,
        "audit": {
            "expected_image_events": counts,
            "events_by_study": per_study,
            "subjects": {"train": len(split["train_subjects"]), "val": len(split["validation_subjects"]), "test": len(split["test_subjects"])},
            "images": {"train": len(split["train_images"]), "val": len(split["validation_images"]), "test": len(split["test_images"])},
            "xu2025_held_out_images_in_gifford_training": 0,
        },
    }
    manifest_path = args.output / "joint-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    channels = json.loads(CHANNELS.read_text(encoding="utf-8"))["ch_names"]
    config = yaml.safe_load(NB068_SOURCE_CONFIG.read_text(encoding="utf-8"))
    steps = config["data"]["study"]["steps"]
    # A list, not a mapping: step order matters and YAML mappings get re-sorted.
    xu_chain = {"name": "Chain", "infra": None, "steps": [steps["source"], steps["filter_stimuli"]]}
    gifford_source = copy.deepcopy(steps["source"])
    gifford_source["name"] = "Gifford2022Large"
    gifford_source["path"] = str(BCI / "data" / "Gifford2022Large")
    config["data"]["study"]["steps"] = {
        "source": {"name": "ConcatStudies", "infra": None, "studies": [xu_chain, gifford_source]},
        "split": steps["split"],
    }
    config["data"]["neuro"]["picks"] = list(channels)
    config["data"]["neuro"]["infra"]["folder"] = str(Path.home() / "nbc")
    config_path = args.output / "joint-source-config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    audit = {
        "manifest_sha256": sha256(manifest_path),
        "source_config_sha256": sha256(config_path),
        "counts": counts,
        "events_by_study": per_study,
        "target_channels": channels,
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit | {"target_channels": len(channels)}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
