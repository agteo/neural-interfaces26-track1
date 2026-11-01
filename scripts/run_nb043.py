"""NB-043: multi-positive contrastive objective on the strict masked EEGNet baseline."""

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
        "--model-seed", "34",
        "--data-seed", "33",
        "--split-seed", "34",
        "--pre-stimulus-mask-samples", "24",
        "--objective", "multi-positive-infonce",
        "--contrastive-temperature", "0.07",
        "--experiment-id", "NB-043",
        "--design-baseline", "NB-038/NB-039 promoted masked EEGNet strict split-seed-34 baseline",
        "--changed-factor", "replace stock single-positive ClipLoss with symmetric multi-positive InfoNCE so repeated trials of the same fixed image target are all positives",
        "--manifest-reference", str(NB026_MANIFEST),
        *sys.argv[1:],
    ]
    main()
