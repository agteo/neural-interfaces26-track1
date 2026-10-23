"""Download Gifford2022Large with resumable, disk-streamed Figshare files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm


def _md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _streaming_figshare_download(self: Any, overwrite: bool = False) -> None:
    """Replacement for NeuralFetch's RAM-buffered Figshare downloader."""
    base_url = "https://api.figshare.com/v2"
    response = requests.get(
        f"{base_url}/articles/{self.study}/files?page_size=1000", timeout=60
    )
    response.raise_for_status()

    self._dl_dir.mkdir(parents=True, exist_ok=True)
    for info in tqdm(json.loads(response.text), desc="Figshare files"):
        if not self._selects(info["name"]):
            continue

        destination = self._dl_dir / info["name"]
        expected_md5 = info.get("computed_md5") or info.get("supplied_md5")
        expected_size = int(info.get("size") or 0)
        if (
            not overwrite
            and destination.exists()
            and (expected_md5 is None or _md5(destination) == expected_md5)
        ):
            continue

        partial = destination.with_name(destination.name + ".part")
        for attempt in range(1, self.max_retries + 1):
            offset = 0 if overwrite or not partial.exists() else partial.stat().st_size
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(
                f"{base_url}/file/download/{info['id']}",
                headers=headers,
                stream=True,
                timeout=(60, 300),
            ) as download:
                if download.status_code not in (200, 206):
                    continue
                append = offset > 0 and download.status_code == 206
                if not append:
                    offset = 0
                mode = "ab" if append else "wb"
                remaining = max(expected_size - offset, 0) or None
                with partial.open(mode) as output, tqdm(
                    total=remaining,
                    unit="B",
                    unit_scale=True,
                    desc=destination.name,
                    leave=True,
                ) as progress:
                    for chunk in download.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            progress.update(len(chunk))

            if expected_size and partial.stat().st_size != expected_size:
                continue
            if expected_md5 is not None and _md5(partial) != expected_md5:
                partial.unlink(missing_ok=True)
                continue
            partial.replace(destination)
            break
        else:
            raise RuntimeError(f"Failed to download and verify {destination.name}")


def main() -> None:
    import neuralset as ns
    from neuralfetch import download

    download.Figshare._download = _streaming_figshare_download
    study = ns.Study(
        name="Gifford2022Large",
        path=Path(r"C:\Users\alext\Documents\BCI\data\Gifford2022Large"),
    )
    study.download()


if __name__ == "__main__":
    main()
