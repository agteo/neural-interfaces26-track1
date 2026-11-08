"""NB-079 step 0: channel, image-identity and leakage audit for Gifford2022Large
pretraining, plus the stage-A split manifest and source configuration.

CPU only; reads headers, cached event tables and a few hundred images.  Writes
``results/NB-079P/prep/``:

* ``audit.json``: per-recording channel coverage of the 32 Xu2025 electrodes,
  pixel check that Xu2025 stimulus ``<i>.jpg`` is Gifford image ``i``, and the
  number of pretraining events removed because their image is held out in the
  Xu2025 cell-5 manifest.
* ``split-manifest.json``: JointParticipantImageHoldout manifest for stage A.
  Train = all 10 Gifford participants x Gifford training images minus the
  200 cell-5 validation images.  Validation (monitoring only) = Gifford/10 x
  the 200 Gifford test images (= the Xu2025 public test images, never used
  for training anywhere).  Test = Gifford/9 x the same test images, reserved
  and never loaded.
* ``gifford-source-config.yaml``: the NB-068 Xu2025 run configuration with the
  study swapped to Gifford2022Large and the EEG picks fixed to the 32 Xu2025
  electrodes in Xu2025 order; every other preprocessing setting is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
BCI = REPO.parent
DATA = BCI / "data"
GIFFORD = DATA / "Gifford2022Large" / "download"
XU2025_STIMULI = DATA / "Xu2025Alljoined" / "download" / "nm000134" / "stimuli"
GIFFORD_EVENTS = BCI / "cache/name=Gifford2022Large-ff196fd9/cache/data/__exca_no_input__-3a94afcb.parquet"
CELL5_MANIFEST = REPO / "results/NB-076/20261105T064247187243Z/split-manifest.json"
NB068_SOURCE_CONFIG = REPO / "results/NB-068/20261030T131918217646Z/runs/nb-068-1195a7bdf460ddacf8b8/config.yaml"
CHANNELS = REPO / "results/gallery/xu2025-channels.json"
VALIDATION_SUBJECT = "Gifford2022Large/10"
TEST_SUBJECT = "Gifford2022Large/9"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gifford_key(path: str) -> tuple[str, str]:
    parts = path.replace("\\", "/").split("/")
    return parts[-2], parts[-1]


def pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((32, 32)), dtype=np.float32).ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "results" / "NB-079P" / "prep")
    parser.add_argument("--pixel-sample", type=int, default=200, help="Random extra images for the identity check")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    target_channels = json.loads(CHANNELS.read_text(encoding="utf-8"))["ch_names"]
    assert len(target_channels) == 32

    # 1. Channel coverage on every Gifford recording (headers only).
    recordings = sorted(GIFFORD.glob("sub-*/ses-*/raw_eeg_*_raw.fif"))
    coverage = {}
    for path in recordings:
        raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
        missing = [c for c in target_channels if c not in raw.ch_names]
        coverage[str(path.relative_to(GIFFORD))] = {
            "n_channels": len(raw.ch_names), "sfreq": raw.info["sfreq"], "missing_targets": missing,
        }
        raw.close()
    n_missing = sum(bool(v["missing_targets"]) for v in coverage.values())
    print(f"{len(recordings)} Gifford recordings; {n_missing} lack any of the 32 Xu2025 electrodes")
    if not recordings or n_missing:
        raise SystemExit("Channel gate failed")

    # 2. Image identity: Xu2025 stimuli/<i>.jpg == Gifford image i (train order, then test).
    meta = np.load(GIFFORD / "image_metadata.npy", allow_pickle=True).item()
    gifford_images = (
        [("training_images", c, f) for c, f in zip(meta["train_img_concepts"], meta["train_img_files"])]
        + [("test_images", c, f) for c, f in zip(meta["test_img_concepts"], meta["test_img_files"])]
    )
    assert len(gifford_images) == 16740
    index_of_key = {(c, f): i for i, (_, c, f) in enumerate(gifford_images)}

    cell5 = json.loads(CELL5_MANIFEST.read_text(encoding="utf-8"))["split"]
    xu_index = lambda p: int(Path(p.replace("\\", "/")).stem)  # noqa: E731
    held_out = sorted({xu_index(p) for p in cell5["validation_images"]} | {xu_index(p) for p in cell5["test_images"]})
    rng = np.random.default_rng(0)
    check = sorted(set(held_out) | set(rng.choice(16740, args.pixel_sample, replace=False).tolist()))
    correlations = []
    for i in check:
        split, concept, name = gifford_images[i]
        a = pixels(XU2025_STIMULI / f"{i:05d}.jpg")
        b = pixels(GIFFORD / split / concept / name)
        correlations.append(float(np.corrcoef(a, b)[0, 1]))
    min_corr = min(correlations)
    print(f"pixel identity on {len(check)} images (all {len(held_out)} held out + random): min corr {min_corr:.6f}")
    if min_corr < 0.99:
        raise SystemExit("Image identity check failed: Xu2025 index does not map to the Gifford image order")

    # 3. Stage-A split on the cached Gifford event table.
    events = pd.read_parquet(GIFFORD_EVENTS)
    images = events.loc[events["type"] == "Image", ["subject", "filepath"]].copy()
    images["index"] = [index_of_key.get(gifford_key(p), -1) for p in images["filepath"]]
    unmapped = images.loc[images["index"] < 0, "filepath"].unique()
    subjects = sorted(images["subject"].unique(), key=lambda s: int(s.rsplit("/", 1)[1]))
    assert len(subjects) == 10 and VALIDATION_SUBJECT in subjects and TEST_SUBJECT in subjects

    cell5_validation = {xu_index(p) for p in cell5["validation_images"]}
    cell5_test = {xu_index(p) for p in cell5["test_images"]}
    path_of_index = images.loc[images["index"] >= 0].drop_duplicates("index").set_index("index")["filepath"]
    train_idx = [i for i in range(16540) if i not in cell5_validation and i in path_of_index.index]
    test_idx = [i for i in range(16540, 16740) if i in path_of_index.index]
    train_images = sorted(path_of_index[train_idx].tolist())
    test_images = sorted(path_of_index[test_idx].tolist())
    split = {
        "train_subjects": subjects,
        "validation_subjects": [VALIDATION_SUBJECT],
        "test_subjects": [TEST_SUBJECT],
        "train_images": train_images,
        "validation_images": test_images,
        "test_images": test_images,
    }
    masks = {
        "train": images.subject.isin(split["train_subjects"]) & images.filepath.isin(train_images),
        "val": images.subject.isin(split["validation_subjects"]) & images.filepath.isin(test_images),
        "test": images.subject.isin(split["test_subjects"]) & images.filepath.isin(test_images),
    }
    removed_validation_events = int((images["index"].isin(cell5_validation)).sum())
    removed_test_events = int((images["index"].isin(cell5_test)).sum())
    manifest = {
        "schema_version": 1,
        "purpose": "NB-079 stage A: Gifford2022Large pretraining split with Xu2025 cell-5 held-out images removed from training",
        "final_training": False,
        "source_metadata": str(GIFFORD_EVENTS),
        "source_metadata_sha256": sha256(GIFFORD_EVENTS),
        "xu2025_cell_manifest": {"path": str(CELL5_MANIFEST), "sha256": sha256(CELL5_MANIFEST)},
        "split": split,
        "audit": {
            "expected_image_events": {k: int(v.sum()) for k, v in masks.items()},
            "subjects": {"train": len(subjects), "val": 1, "test": 1},
            "images": {"train": len(train_images), "val": len(test_images), "test": len(test_images)},
            "removed_events_cell5_validation_images": removed_validation_events,
            "events_on_test_images_never_trained": removed_test_events,
            "unmapped_image_paths": len(unmapped),
            "discarded_image_events": int(len(images) - masks["train"].sum() - masks["val"].sum() - masks["test"].sum()),
        },
    }
    train_xu = {index_of_key[gifford_key(p)] for p in train_images}
    assert not train_xu & cell5_validation and not train_xu & cell5_test, "held-out image leaked into stage-A training"
    (args.output / "split-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["audit"], indent=2))

    # 4. Source configuration: Xu2025 recipe, Gifford study, fixed 32-electrode picks.
    config = yaml.safe_load(NB068_SOURCE_CONFIG.read_text(encoding="utf-8"))
    steps = config["data"]["study"]["steps"]
    source = steps["source"]
    source["name"] = "Gifford2022Large"
    source["path"] = str(DATA / "Gifford2022Large")
    config["data"]["study"]["steps"] = {"source": source, "split": steps["split"]}
    config["data"]["neuro"]["picks"] = list(target_channels)
    # The 32 picks make the EEG cache folder name 143 characters long; under
    # the default BCI\cache root that exceeds Windows' 260-character MAX_PATH
    # (LongPathsEnabled is off).  A short root keeps paths near 250.
    config["data"]["neuro"]["infra"]["folder"] = str(Path.home() / "nbc")
    (args.output / "gifford-source-config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    audit = {
        "target_channels": target_channels,
        "gifford_recordings": len(recordings),
        "channel_coverage": "32/32 exact name matches on every recording",
        "recordings": coverage,
        "image_identity": {
            "rule": "Xu2025 stimuli/<i>.jpg is Gifford image i (16,540 training images in metadata order, then 200 test images)",
            "checked": len(check), "min_pixel_correlation": min_corr,
        },
        "leakage": {
            "cell5_validation_images_removed_from_training": len(cell5_validation),
            "cell5_test_images_never_in_training": len(cell5_test),
            "note": "the Xu2025 large-gallery metric ranks all 16,740 images; 16,340 of them are already training images "
                    "for the Xu2025 fine-tuning participants, so stage A adds new participants, not new image exposure",
        },
        "datasets": {
            "Gifford2022Large": "THINGS-EEG2 (Gifford et al. 2022), public; same THINGS stimulus set as Xu2025; declare in the method description",
        },
        "manifest_sha256": sha256(args.output / "split-manifest.json"),
        "source_config_sha256": sha256(args.output / "gifford-source-config.yaml"),
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
