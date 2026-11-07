"""NB-080: gallery-negative InfoNCE on the fifth strict cell.

Identical to NB-076 (split seed 37 with four prior validation cells excluded,
model seed 34, data seed 33, normalization then 24/120 mask, 30 epochs x 10
window-hours, batch 64, batch-rank checkpoint selection) except the training
objective: a cross-entropy over all 16,340 training-image DINOv2 targets
instead of the stock 64-way in-batch ClipLoss.  NB-076/NB-077 is the paired
baseline; the decision metric is the large-gallery evaluation
(``scripts/large_gallery_eval.py``) on the same two validation participants.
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
GALLERY = REPO / "results" / "gallery" / "xu2025-dinov2-gallery.npz"
NB076_MANIFEST = REPO / "results" / "NB-076" / "20261105T064247187243Z" / "split-manifest.json"


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-080" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33", "--split-seed", "37",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--exclude-validation-manifest", str(NB074_MANIFEST),
        "--manifest-reference", str(NB076_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--objective", "gallery-infonce", "--gallery-targets", str(GALLERY), "--gallery-temperature", "0.07",
        "--experiment-id", "NB-080",
        "--design-baseline", "NB-076 strict normalized/masked seed-34 EEGNet control (cell 5)",
        "--changed-factor", "replace the 64-way in-batch ClipLoss with a cross-entropy over all 16,340 training-image targets (gallery InfoNCE, temperature 0.07)",
        *extra,
    ]
    main()
