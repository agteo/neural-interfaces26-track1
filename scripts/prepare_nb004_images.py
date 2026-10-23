"""Download and extract the public THINGS-EEG2 stimulus-image bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import osfclient
from pyunpack import Archive


PROJECT = "y63gw"
REQUIRED_FILES = {
    "image_metadata.npy",
    "training_images.zip",
    "test_images.zip",
    "LICENSE.txt",
}


def download_bundle(download_dir: Path) -> None:
    project = osfclient.OSF().project(PROJECT)
    sources = {
        source.path.lstrip("/"): source
        for storage in project.storages
        for source in storage.files
    }
    missing = REQUIRED_FILES.difference(sources)
    if missing:
        raise RuntimeError(f"OSF project {PROJECT} is missing: {sorted(missing)}")

    for name in sorted(REQUIRED_FILES):
        source = sources[name]
        destination = download_dir / name
        expected_size = int(source.size)
        if destination.exists() and destination.stat().st_size == expected_size:
            print(f"Verified existing {name}", flush=True)
            continue

        partial = destination.with_name(destination.name + ".part")
        partial.unlink(missing_ok=True)
        print(f"Downloading {name} ({expected_size / 1e6:.1f} MB)", flush=True)
        with partial.open("wb") as stream:
            source.write_to(stream)
        if partial.stat().st_size != expected_size:
            raise RuntimeError(
                f"Incomplete {name}: {partial.stat().st_size} of {expected_size} bytes"
            )
        partial.replace(destination)


def extract_images(download_dir: Path, archive_name: str, folder_name: str) -> None:
    archive = download_dir / archive_name
    folder = download_dir / folder_name
    marker = download_dir / f"{archive.stem}_success.txt"
    if marker.exists() and folder.is_dir() and any(folder.rglob("*.jpg")):
        print(f"Verified existing {folder_name}", flush=True)
        archive.unlink(missing_ok=True)
        return

    if folder.exists():
        raise RuntimeError(f"Refusing to overlay unverified image folder: {folder}")
    print(f"Extracting {archive.name}", flush=True)
    Archive(str(archive)).extractall(str(download_dir))
    if not folder.is_dir() or not any(folder.rglob("*.jpg")):
        raise RuntimeError(f"No JPG images found after extracting {archive}")
    marker.touch()
    archive.unlink()
    print(f"Verified {folder_name}; archive removed", flush=True)


def validate_metadata(download_dir: Path) -> None:
    metadata = np.load(download_dir / "image_metadata.npy", allow_pickle=True).item()
    required_keys = {
        "train_img_concepts",
        "train_img_files",
        "test_img_concepts",
        "test_img_files",
    }
    missing = required_keys.difference(metadata)
    if missing:
        raise RuntimeError(f"Image metadata is missing keys: {sorted(missing)}")

    for split in ("train", "test"):
        concepts = metadata[f"{split}_img_concepts"]
        files = metadata[f"{split}_img_files"]
        if len(concepts) != len(files) or not len(files):
            raise RuntimeError(f"Invalid {split} image metadata")
        folder = download_dir / f"{split}ing_images" if split == "train" else download_dir / "test_images"
        missing_files = [
            folder / str(concept) / str(filename)
            for concept, filename in zip(concepts, files)
            if not (folder / str(concept) / str(filename)).is_file()
        ]
        if missing_files:
            raise RuntimeError(
                f"{len(missing_files)} {split} metadata paths are absent; first: "
                f"{missing_files[0]}"
            )
        print(f"Verified {len(files)} {split} metadata image paths", flush=True)


def main() -> None:
    download_dir = Path(
        r"C:\Users\alext\Documents\BCI\data\Gifford2022Large\download"
    )
    download_dir.mkdir(parents=True, exist_ok=True)
    download_bundle(download_dir)
    extract_images(download_dir, "training_images.zip", "training_images")
    extract_images(download_dir, "test_images.zip", "test_images")
    validate_metadata(download_dir)
    print("THINGS-EEG2 stimulus images downloaded and verified.", flush=True)


if __name__ == "__main__":
    main()
