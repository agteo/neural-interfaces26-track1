"""Prepare THINGS-EEG2 EEG files without keeping every intermediate copy.

The upstream NeuralFetch downloader extracts every subject before converting any
recordings and only removes archives at the very end.  This script instead
extracts, converts, verifies, and cleans one subject at a time so that NB-004 can
be prepared on a disk that cannot hold all three representations simultaneously.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import subprocess
import sys

import mne
from pyunpack import Archive

from neuralfetch.studies.gifford2022large import Gifford2022Large


EXPECTED_RECORDINGS = 8


def verify_fif(path: Path, expected_channels: int, expected_samples: int) -> None:
    """Reopen a saved FIF and verify its essential dimensions."""
    raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
    try:
        if len(raw.ch_names) != expected_channels:
            raise RuntimeError(
                f"{path} has {len(raw.ch_names)} channels; expected {expected_channels}"
            )
        if raw.n_times != expected_samples:
            raise RuntimeError(
                f"{path} has {raw.n_times} samples; expected {expected_samples}"
            )
    finally:
        raw.close()


def convert_recording(source: Path) -> None:
    destination = source.with_name(source.stem + "_raw.fif")
    raw = Gifford2022Large._create_raw_from_npy(source)
    expected_channels = len(raw.ch_names)
    expected_samples = raw.n_times
    try:
        raw.save(destination, overwrite=True, verbose="ERROR")
    finally:
        raw.close()
        del raw
        gc.collect()

    verify_fif(destination, expected_channels, expected_samples)
    source.unlink()
    source.with_name(source.stem + "_success.txt").touch()
    print(f"Verified {destination}; removed {source}", flush=True)


def subject_is_complete(subject_dir: Path) -> bool:
    recordings = sorted(subject_dir.glob("ses-*/raw_eeg_*_raw.fif"))
    if len(recordings) != EXPECTED_RECORDINGS:
        return False
    for recording in recordings:
        raw = mne.io.read_raw_fif(recording, preload=False, verbose="ERROR")
        try:
            if len(raw.ch_names) != 64 or raw.n_times <= 0:
                return False
        finally:
            raw.close()
    return not any(subject_dir.glob("ses-*/raw_eeg_*.npy"))


def prepare_subject(download_dir: Path, subject: int) -> None:
    label = f"sub-{subject:02d}"
    archive = download_dir / f"{label}.zip"
    subject_dir = download_dir / label
    extraction_marker = download_dir / f"{label}_success.txt"

    if subject_is_complete(subject_dir):
        archive.unlink(missing_ok=True)
        print(f"{label}: already complete", flush=True)
        return

    if not extraction_marker.exists():
        if not archive.exists():
            raise FileNotFoundError(f"Missing archive for incomplete {label}: {archive}")
        if subject_dir.exists():
            raise RuntimeError(
                f"Refusing to overlay an unverified partial directory: {subject_dir}"
            )
        print(f"{label}: extracting {archive.name}", flush=True)
        Archive(str(archive)).extractall(str(download_dir))
        extraction_marker.touch()

    sources = sorted(subject_dir.glob("ses-*/raw_eeg_*.npy"))
    existing = sorted(subject_dir.glob("ses-*/raw_eeg_*_raw.fif"))
    if len(sources) + len(existing) != EXPECTED_RECORDINGS:
        raise RuntimeError(
            f"{label}: found {len(sources)} NPY and {len(existing)} FIF recordings; "
            f"expected {EXPECTED_RECORDINGS} total"
        )

    for source in sources:
        print(f"{label}: converting {source.relative_to(download_dir)}", flush=True)
        convert_recording(source)

    if not subject_is_complete(subject_dir):
        raise RuntimeError(f"{label}: final verification failed; archive retained")

    archive.unlink(missing_ok=True)
    print(f"{label}: complete; archive removed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"C:\Users\alext\Documents\BCI\data\Gifford2022Large"),
    )
    parser.add_argument("--subject", type=int, choices=range(1, 11))
    args = parser.parse_args()
    download_dir = args.dataset_root / "download"
    if not download_dir.is_dir():
        raise FileNotFoundError(download_dir)

    if args.subject is not None:
        prepare_subject(download_dir, args.subject)
        return

    # A fresh process per subject is intentional on Windows: it guarantees that
    # any deleted NPY file handles are released before the next ZIP is expanded.
    for subject in range(1, 11):
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--dataset-root",
            str(args.dataset_root),
            "--subject",
            str(subject),
        ]
        subprocess.run(command, check=True)
    print("All 10 subjects converted and verified.", flush=True)


if __name__ == "__main__":
    main()
