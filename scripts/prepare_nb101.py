"""NB-101 step 0: THINGS-EEG1 download, conversion, leakage audit and stage-A split.

Three subcommands, run in order (CPU and network only, no GPU):

``images``
    Download and extract the THINGS image database to ``BCI/data/THINGS-images``
    (about 5 GB, password-protected: set ``NEURALFETCH_THINGS_PASSWORD`` to the
    password in ``password_images.txt`` at https://osf.io/jum2f/files/52wrx).
``convert``
    For each participant of OpenNeuro ds003825 (THINGS-EEG1, 50 participants,
    63 channels at 1000 Hz, referenced online to Cz): download that
    participant only, restore Cz as the reference channel, re-reference to the
    average, interpolate any other missing Xu2025 electrode (at most
    ``--max-interpolated``), keep the 32 Xu2025 electrodes in Xu2025 order,
    resample to 250 Hz, save ``BCI/data/Things1Derived/eeg/sub-XX_eeg.fif`` and
    the image events as ``events/sub-XX.parquet``, then delete the raw files
    (unless ``--keep-raw``).  Resumable: converted participants are skipped.
    About 0.8 GB downloaded and 0.1 GB kept per participant.
``manifest``
    Build ``results/NB-101P/prep/``: the stage-A split (Gifford stage-A cell of
    NB-079P plus THINGS-EEG1) and the source configuration (``ConcatStudies``
    of Gifford2022Large and ``Things1Derived``).  Leakage rules:

    * every THINGS-EEG1 event whose **concept** is one of the 200 THINGS-EEG2
      test concepts is removed (the Xu2025 held-out test images are those
      concepts' images; removing the whole concept keeps the held-out metric
      zero-shot, as it is for Gifford and Xu2025 training);
    * every event whose **image** is one of the 200 Xu2025 cell-5 validation
      images is removed (same rule as NB-079P);
    * images are matched by THINGS filename (``aardvark_01b.jpg``), and concepts
      by THINGS concept name, both taken from Gifford's ``image_metadata.npy``;
      the run stops if fewer than 95% of THINGS-EEG1 concepts match, because
      the rules would then be unreliable.

    It counts the distinct THINGS-EEG1 images that are not among Xu2025's
    16,740 and stops if there are fewer than ``--min-new-images`` (default
    3,000): the point of NB-101 is new images, not more trials of known ones.

Data sources to declare in the method description: THINGS-EEG1 (Grootswagers
et al. 2022, CC0) and the THINGS image database (Hebart et al. 2019).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
BCI = REPO.parent
DATA = BCI / "data"
RAW = DATA / "Grootswagers2022Human"
THINGS_IMAGES = DATA / "THINGS-images"
DERIVED = DATA / "Things1Derived"
# participants.tsv: "incorrectly used 128-channel set-up, but only 64 connected"
# (FCz reference, half the channels unconnected), so they are not converted.
EXCLUDED = {49: "128-channel set-up, only 64 connected", 50: "128-channel set-up, only 64 connected"}
GIFFORD = DATA / "Gifford2022Large" / "download"
GIFFORD_PREP = REPO / "results" / "NB-079P" / "prep"
CELL5_MANIFEST = REPO / "results/NB-076/20261105T064247187243Z/split-manifest.json"
CHANNELS = REPO / "results/gallery/xu2025-channels.json"
PREP = REPO / "results" / "NB-101P" / "prep"
DATASET, TAG = "ds003825", "1.2.0"
STUDY = "Things1Derived"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def targets() -> list[str]:
    names = json.loads(CHANNELS.read_text(encoding="utf-8"))["ch_names"]
    assert len(names) == 32
    return list(names)


def subject_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    if not all(1 <= k <= 50 for k in out):
        raise SystemExit("participants are 1 to 50")
    return sorted(set(out))


# ---------------------------------------------------------------- images

def cmd_images(_: argparse.Namespace) -> None:
    if THINGS_IMAGES.exists():
        n = sum(1 for _ in THINGS_IMAGES.glob("*/*.jpg"))
        print(f"THINGS-images already at {THINGS_IMAGES} ({n} images)")
        return
    from neuralfetch.utils.data import download_things_images

    RAW.mkdir(parents=True, exist_ok=True)
    path = download_things_images(RAW, fail_on_error=True)  # installs RAW/../THINGS-images
    n = sum(1 for _ in Path(path).glob("*/*.jpg"))
    print(f"THINGS-images installed at {path} ({n} images)")


# ---------------------------------------------------------------- convert

def _events_table(tsv: Path, duration_s: float) -> tuple[pd.DataFrame, dict]:
    events = pd.read_csv(tsv, sep="\t")
    for col in ("onset", "stim"):
        if col not in events.columns:
            raise SystemExit(f"{tsv.name}: no '{col}' column; columns are {list(events.columns)}")
    events = events.loc[events["stim"].notna()].copy()
    onset = events["onset"].to_numpy(dtype=float)
    step = float(np.median(np.diff(np.sort(onset))))
    # RSVP at 10 Hz: 0.1 s between images, i.e. 100 if onsets are in samples at 1000 Hz.
    if 80 <= step <= 120:
        unit = 1e-3
    elif 0.08 <= step <= 0.12:
        unit = 1.0
    else:
        raise SystemExit(f"{tsv.name}: median onset step {step}; expected 0.1 s or 100 samples")
    start = onset * unit
    if start.max() > duration_s or start.min() < 0:
        raise SystemExit(f"{tsv.name}: onsets outside the recording ({start.min():.1f}-{start.max():.1f} s of {duration_s:.1f} s)")
    if "duration" in events.columns and events["duration"].notna().all():
        dur = events["duration"].to_numpy(dtype=float) * unit
        # ds003825 gives onsets in seconds but durations in ms (50 = 50 ms): an
        # image cannot outlast the 0.1 s RSVP step, so larger values are ms.
        if np.median(dur) > 0.1 + 1e-9:
            dur = dur * 1e-3
        if not (0 < np.median(dur) <= 0.1 + 1e-9):
            raise SystemExit(f"{tsv.name}: median image duration {np.median(dur)} s; expected <= 0.1 s")
    else:
        dur = np.full(len(events), 0.05)
    parts = events["stim"].astype(str).str.replace("\\", "/", regex=False).str.split("/")
    category = parts.str[-2]
    filename = parts.str[-1]
    filepath = [str(THINGS_IMAGES / c / f) for c, f in zip(category, filename)]
    missing = [p for p in sorted(set(filepath)) if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"{tsv.name}: {len(missing)} images not in THINGS-images, e.g. {missing[:3]}")
    table = pd.DataFrame({
        "type": "Image", "filepath": filepath, "start": start, "duration": dur,
        "category": category.to_numpy(), "stem": [Path(f).stem for f in filename],
    })
    return table, {"onset_unit_s": unit, "median_step_s": step * unit, "n_events": len(table),
                   "n_images": int(table["filepath"].nunique())}


def cmd_convert(args: argparse.Namespace) -> None:
    import mne
    import openneuro as on

    if not THINGS_IMAGES.exists():
        raise SystemExit("THINGS-images missing; run the 'images' subcommand first")
    channels = targets()
    (DERIVED / "eeg").mkdir(parents=True, exist_ok=True)
    (DERIVED / "events").mkdir(parents=True, exist_ok=True)
    index_path = DERIVED / "converted.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {
        "dataset": f"{DATASET} {TAG}", "target_channels": channels, "sfreq": args.sfreq, "subjects": {}}
    if index["target_channels"] != channels or index["sfreq"] != args.sfreq:
        raise SystemExit("converted.json was made with other channels or sampling rate; use a fresh folder")
    download = RAW / "download"
    for k in subject_list(args.subjects):
        if str(k) in index["subjects"]:
            print(f"sub-{k:02}: already converted")
            continue
        if k in EXCLUDED:
            print(f"sub-{k:02}: excluded ({EXCLUDED[k]})")
            shutil.rmtree(download / f"sub-{k:02}", ignore_errors=True)
            continue
        sub = f"sub-{k:02}"
        print(f"{sub}: downloading", flush=True)
        on.download(dataset=DATASET, tag=TAG, target_dir=download,
                    include=[f"{sub}/eeg/{sub}_task-rsvp_eeg.*", f"{sub}/eeg/{sub}_task-rsvp_events.tsv"],
                    max_concurrent_downloads=4)
        folder = download / sub / "eeg"
        raw = mne.io.read_raw_brainvision(folder / f"{sub}_task-rsvp_eeg.vhdr", preload=True, verbose="ERROR")
        original = list(raw.ch_names)
        if raw.info["sfreq"] != 1000:
            raise SystemExit(f"{sub}: sampling rate {raw.info['sfreq']}, expected 1000")
        raw.pick("eeg")
        if "Cz" not in raw.ch_names:
            mne.add_reference_channels(raw, ["Cz"], copy=False)  # data are Cz-referenced: Cz is 0
        missing = [c for c in channels if c not in raw.ch_names]
        if len(missing) > args.max_interpolated:
            raise SystemExit(f"{sub}: {len(missing)} Xu2025 electrodes missing ({missing}); limit {args.max_interpolated}")
        if missing:
            info = mne.create_info(missing, raw.info["sfreq"], "eeg")
            raw.add_channels([mne.io.RawArray(np.zeros((len(missing), raw.n_times)), info, verbose="ERROR")],
                             force_update_info=True)
        raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
        position = lambda c: raw.info["chs"][raw.ch_names.index(c)]["loc"][:3]  # noqa: E731
        unplaced = [c for c in channels if np.isnan(position(c)).any() or not np.any(position(c))]
        if unplaced:
            raise SystemExit(f"{sub}: no standard_1005 position for {unplaced}")
        raw.info["bads"] = list(missing)
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")  # bads excluded from the mean
        if missing:
            raw.interpolate_bads(reset_bads=True, mode="accurate", verbose="ERROR")
        raw.pick(channels)
        raw.reorder_channels(channels)
        raw.resample(args.sfreq, verbose="ERROR")
        duration = raw.n_times / raw.info["sfreq"]
        table, stats = _events_table(folder / f"{sub}_task-rsvp_events.tsv", duration)
        raw.save(DERIVED / "eeg" / f"{sub}_eeg.fif", fmt="single", overwrite=True, verbose="ERROR")
        table.to_parquet(DERIVED / "events" / f"{sub}.parquet", index=False)
        index["subjects"][str(k)] = {
            "original_channels": len(original), "interpolated": missing, "cz_restored_as_reference": "Cz" not in original,
            "duration_s": round(duration, 1), **stats,
        }
        tmp = index_path.with_suffix(".json.tmp")  # atomic: an interrupt never leaves a half-written index
        tmp.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, index_path)
        print(f"{sub}: {stats['n_events']} events, {stats['n_images']} images, {duration / 60:.1f} min; "
              f"interpolated {missing or 'none'}", flush=True)
        del raw
        if not args.keep_raw:
            shutil.rmtree(download / sub, ignore_errors=True)
    print(f"{len(index['subjects'])} participants converted in {DERIVED}")


# ---------------------------------------------------------------- manifest

def pixels(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("L").resize((32, 32)), dtype=np.float32).ravel()


def cmd_manifest(args: argparse.Namespace) -> None:
    index = json.loads((DERIVED / "converted.json").read_text(encoding="utf-8"))
    subjects = sorted(index["subjects"], key=int)
    if len(subjects) < args.min_participants:
        raise SystemExit(f"only {len(subjects)} participants converted; need {args.min_participants}")
    frames = []
    for s in subjects:
        frame = pd.read_parquet(DERIVED / "events" / f"sub-{int(s):02}.parquet")
        frame["subject"] = f"{STUDY}/{int(s)}"
        frames.append(frame)
    events = pd.concat(frames, ignore_index=True)
    events["filename"] = events["filepath"].map(lambda p: Path(p).name)

    # THINGS identities from Gifford (= Xu2025 index order: 16,540 training images, then 200 test images).
    meta = np.load(GIFFORD / "image_metadata.npy", allow_pickle=True).item()
    xu_files = list(meta["train_img_files"]) + list(meta["test_img_files"])
    gifford_dirs = list(meta["train_img_concepts"]) + list(meta["test_img_concepts"])
    assert len(xu_files) == 16740 and len(set(xu_files)) == 16740, "THINGS filenames are not unique keys"
    xu_index_of_file = {f: i for i, f in enumerate(xu_files)}
    # Gifford names concepts "<5-digit THINGS index>_<folder>" (e.g. 00010_aircraft_carrier);
    # THINGS-EEG1 uses the bare THINGS-images folder name.  Strip the index after
    # checking it is the folder's position in sorted THINGS-images.
    folders = sorted(p.name for p in THINGS_IMAGES.iterdir() if p.is_dir())

    def bare(concept: str) -> str:
        number, name = concept.split("_", 1)
        if not (len(number) == 5 and number.isdigit() and folders[int(number) - 1] == name):
            raise SystemExit(f"Gifford concept {concept!r} does not match THINGS-images folder order")
        return name

    test_concepts = {bare(c) for c in meta["test_img_concepts_THINGS"]}
    all_concepts = {bare(c) for c in meta["train_img_concepts_THINGS"]} | test_concepts
    assert len(test_concepts) == 200

    eeg1_concepts = set(events["category"])
    matched = len(eeg1_concepts & all_concepts) / len(eeg1_concepts)
    print(f"THINGS-EEG1 concepts: {len(eeg1_concepts)}; {100 * matched:.1f}% match Gifford/THINGS concept names")
    if matched < 0.95:
        raise SystemExit("concept names do not match; the leakage rules would be unreliable")

    cell5 = json.loads(CELL5_MANIFEST.read_text(encoding="utf-8"))["split"]
    xu_i = lambda p: int(Path(p.replace("\\", "/")).stem)  # noqa: E731
    validation_files = {xu_files[xu_i(p)] for p in cell5["validation_images"]}
    test_files = {xu_files[xu_i(p)] for p in cell5["test_images"]}
    assert test_files == set(meta["test_img_files"]), "cell-5 test images are not the 200 THINGS-EEG2 test images"

    drop_concept = events["category"].isin(test_concepts)
    drop_validation = events["filename"].isin(validation_files)
    kept = events.loc[~drop_concept & ~drop_validation]
    assert not kept["filename"].isin(test_files | validation_files).any()
    assert not kept["category"].isin(test_concepts).any()

    # Same pixels behind the same filename? (Only affects the new-image count, not leakage.)
    shared = sorted(set(kept["filename"]) & set(xu_index_of_file))
    rng = np.random.default_rng(0)
    sample = rng.choice(len(shared), min(args.pixel_sample, len(shared)), replace=False) if shared else []
    split_dir = lambda i: "training_images" if i < 16540 else "test_images"  # noqa: E731
    correlations = []
    for j in sample:
        name = shared[j]
        i = xu_index_of_file[name]
        concept = kept.loc[kept["filename"] == name, "category"].iloc[0]
        a = pixels(THINGS_IMAGES / concept / name)
        b = pixels(GIFFORD / split_dir(i) / gifford_dirs[i] / name)
        correlations.append(float(np.corrcoef(a, b)[0, 1]))
    min_corr = min(correlations) if correlations else None
    kept_images = sorted(kept["filepath"].unique())
    n_new = len(set(kept["filename"]) - set(xu_index_of_file))
    print(f"kept {len(kept)} of {len(events)} THINGS-EEG1 events; {len(kept_images)} distinct images, "
          f"{len(shared)} also Xu2025 images (pixel check min corr {min_corr}), {n_new} new")
    if n_new < args.min_new_images:
        raise SystemExit(f"only {n_new} new images (< {args.min_new_images}); NB-101 would add trials, not images")

    gifford = json.loads((GIFFORD_PREP / "split-manifest.json").read_text(encoding="utf-8"))
    gifford_audit = json.loads((GIFFORD_PREP / "audit.json").read_text(encoding="utf-8"))
    if sha256(GIFFORD_PREP / "split-manifest.json") != gifford_audit["manifest_sha256"]:
        raise SystemExit("Gifford prep manifest does not match its audit; rerun prepare_nb079.py")
    gs = gifford["split"]
    eeg1_subjects = [f"{STUDY}/{int(s)}" for s in subjects]
    split = {
        "train_subjects": list(gs["train_subjects"]) + eeg1_subjects,
        "validation_subjects": gs["validation_subjects"],
        "test_subjects": gs["test_subjects"],
        "train_images": sorted(gs["train_images"]) + kept_images,
        "validation_images": gs["validation_images"],
        "test_images": gs["test_images"],
    }
    gexp = gifford["audit"]["expected_image_events"]
    expected = {"train": gexp["train"] + len(kept), "val": gexp["val"], "test": gexp["test"]}
    PREP.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "purpose": "NB-101 stage A: Gifford2022Large stage-A cell plus THINGS-EEG1 (test concepts and cell-5 validation images removed)",
        "final_training": False,
        "sources": {
            "gifford_manifest": {"path": str(GIFFORD_PREP / "split-manifest.json"), "sha256": sha256(GIFFORD_PREP / "split-manifest.json")},
            "xu2025_cell_manifest": {"path": str(CELL5_MANIFEST), "sha256": sha256(CELL5_MANIFEST)},
            "things1_converted": {"path": str(DERIVED / "converted.json"), "sha256": sha256(DERIVED / "converted.json")},
        },
        "split": split,
        "audit": {
            "expected_image_events": expected,
            "subjects": {"train": len(split["train_subjects"]), "val": len(split["validation_subjects"]), "test": len(split["test_subjects"])},
            "images": {"train": len(split["train_images"]), "val": len(split["validation_images"]), "test": len(split["test_images"])},
            "things1": {
                "participants": len(subjects), "events": len(events),
                "removed_events_test_concepts": int(drop_concept.sum()),
                "removed_events_cell5_validation_images": int((drop_validation & ~drop_concept).sum()),
                "kept_events": len(kept), "kept_images": len(kept_images),
                "kept_images_also_in_xu2025": len(shared), "new_images": n_new,
                "pixel_check": {"checked": len(correlations), "min_correlation": min_corr},
            },
        },
    }
    manifest_path = PREP / "split-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    config = yaml.safe_load((GIFFORD_PREP / "gifford-source-config.yaml").read_text(encoding="utf-8"))
    steps = config["data"]["study"]["steps"]
    gifford_source = steps["source"]
    if gifford_source["name"] != "Gifford2022Large":
        raise SystemExit("unexpected Gifford source config")
    things_source = copy.deepcopy(gifford_source)
    things_source["name"] = STUDY
    things_source["path"] = str(DERIVED)
    # The study cache is keyed on the config, not on file contents: tie it to this conversion.
    things_source["version"] = sha256(DERIVED / "converted.json")[:12]
    config["data"]["study"]["steps"] = {
        "source": {"name": "ConcatStudies", "infra": None, "studies": [gifford_source, things_source]},
        "split": steps["split"],
    }
    if config["data"]["neuro"]["picks"] != targets():
        raise SystemExit("Gifford config picks are not the 32 Xu2025 electrodes")
    config_path = PREP / "source-config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    audit = {"manifest_sha256": sha256(manifest_path), "source_config_sha256": sha256(config_path),
             **manifest["audit"]}
    (PREP / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["audit"], indent=2))
    print(f"wrote {PREP}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("images", help="download the THINGS image database")
    convert = sub.add_parser("convert", help="download and convert THINGS-EEG1 participants")
    convert.add_argument("--subjects", default="1-50", help="e.g. 1-50 or 1-5,9")
    convert.add_argument("--sfreq", type=float, default=250.0)
    convert.add_argument("--max-interpolated", type=int, default=3, help="besides Cz")
    convert.add_argument("--keep-raw", action="store_true")
    manifest = sub.add_parser("manifest", help="leakage audit, stage-A split and source config")
    manifest.add_argument("--min-new-images", type=int, default=3000)
    manifest.add_argument("--min-participants", type=int, default=20)
    manifest.add_argument("--pixel-sample", type=int, default=300)
    args = parser.parse_args()
    {"images": cmd_images, "convert": cmd_convert, "manifest": cmd_manifest}[args.command](args)


if __name__ == "__main__":
    main()
