"""NB-068: third-split seed-34 no-teacher control."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB053_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-053\20261029T053539967593Z\split-manifest.json")
NB051_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-051\20261029T041248795431Z\split-manifest.json")


def _take(name: str) -> str:
    if name not in sys.argv:
        raise SystemExit(f"NB-068 requires {name} <NB067-split-manifest.json>")
    index = sys.argv.index(name)
    if index + 1 >= len(sys.argv):
        raise SystemExit(f"NB-068 requires a value after {name}")
    value = sys.argv[index + 1]
    del sys.argv[index:index + 2]
    return value


if __name__ == "__main__":
    manifest = _take("--manifest")
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33", "--split-seed", "35",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--manifest-reference", manifest,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-068",
        "--design-baseline", "NB-067 third-split teacher source; seed-34 no-teacher paired control",
        "--changed-factor", "change only fresh model initialization seed from 33 to 34; no teacher or objective change",
        *sys.argv[1:],
    ]
    main()
