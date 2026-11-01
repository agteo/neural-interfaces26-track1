"""NB-053: first-split replication of normalized masked strict EEGNet."""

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
        "--model-seed", "33",
        "--data-seed", "33",
        "--split-seed", "33",
        "--pre-stimulus-mask-samples", "24",
        "--per-window-channel-normalize",
        "--experiment-id", "NB-053",
        "--design-baseline", "NB-030/NB-031 first-split masked strict EEGNet",
        "--changed-factor", "add stateless per-window, per-channel temporal normalization after existing preprocessing and before the fixed 24/120 leading zero mask",
        "--manifest-reference", str(NB018_MANIFEST),
        *sys.argv[1:],
    ]
    main()
