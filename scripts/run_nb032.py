"""NB-032: second strict-split replication of the pre-stimulus zero-mask."""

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
        "--experiment-id", "NB-032",
        "--design-baseline", "NB-026 strict seed-33 joint-holdout EEGNet",
        "--manifest-reference", str(NB026_MANIFEST),
        *sys.argv[1:],
    ]
    main()
