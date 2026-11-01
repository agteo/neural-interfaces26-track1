"""NB-063: seed-34 first-split normalized-and-masked EEGNet control."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB018_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "30",
        "--model-seed", "34",
        "--data-seed", "33",
        "--split-seed", "33",
        "--pre-stimulus-mask-samples", "24",
        "--per-window-channel-normalize",
        "--experiment-id", "NB-063",
        "--design-baseline", "NB-053 first-split normalized/masked strict EEGNet; seed-34 paired control",
        "--changed-factor", "change only fresh model initialization seed from 33 to 34; no teacher or objective change",
        "--manifest-reference", str(NB018_MANIFEST),
        *sys.argv[1:],
    ]
    main()
