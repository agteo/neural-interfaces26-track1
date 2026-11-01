"""NB-055: seed-control replication of normalized masked strict EEGNet."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB026_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-026\20261027T105603524151Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "30",
        "--model-seed", "33",
        "--data-seed", "33",
        "--split-seed", "34",
        "--pre-stimulus-mask-samples", "24",
        "--per-window-channel-normalize",
        "--experiment-id", "NB-055",
        "--design-baseline", "NB-032/NB-033 second-split seed-33 masked strict EEGNet",
        "--changed-factor", "add stateless per-window, per-channel temporal normalization after existing preprocessing and before the fixed 24/120 leading zero mask",
        "--manifest-reference", str(NB026_MANIFEST),
        *sys.argv[1:],
    ]
    main()
