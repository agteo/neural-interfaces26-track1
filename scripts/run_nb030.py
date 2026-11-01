"""NB-030: strict EEGNet pre-stimulus zero-mask ablation."""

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
        "--experiment-id", "NB-030",
        "--design-baseline", "NB-018 strict seed-33 joint-holdout EEGNet",
        "--manifest-reference", str(NB018_MANIFEST),
        *sys.argv[1:],
    ]
    main()
