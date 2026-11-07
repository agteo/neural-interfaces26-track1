"""NB-081: three training passes instead of one on the fifth strict cell.

Identical to NB-076 (split seed 37 with four prior validation cells excluded,
model seed 34, data seed 33, stock ClipLoss, normalization then 24/120 mask,
10 window-hours per epoch, batch 64, batch-rank checkpoint selection) except
``--epochs 90``: about three passes over the 1.05 million training windows
instead of one.  NB-076 / LG-076 is the paired baseline; the decision metric
is the large-gallery evaluation on the same two validation participants.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
NB076_MANIFEST = REPO / "results" / "NB-076" / "20261105T064247187243Z" / "split-manifest.json"


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-081" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "90", "--model-seed", "34", "--data-seed", "33", "--split-seed", "37",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--exclude-validation-manifest", str(NB074_MANIFEST),
        "--manifest-reference", str(NB076_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-081",
        "--design-baseline", "NB-076 strict normalized/masked seed-34 EEGNet control (cell 5, 30 epochs)",
        "--changed-factor", "training budget 90 epochs x 10 window-hours (about three passes) instead of 30 epochs (about one pass); OneCycle schedule stretches accordingly",
        *extra,
    ]
    main()
