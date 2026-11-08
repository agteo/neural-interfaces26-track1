"""NB-084: double the EEGNet width again (F1=64, D=4, F2=256).

Identical to NB-082 (fifth strict cell, 16 training participants, model seed
34, data seed 33, stock ClipLoss, normalization then 24/120 mask, 90 epochs x
10 window-hours, batch 64, patience 90, batch-rank selection) except the
network width: about 1.26 million parameters instead of 617,000.  NB-082 /
LG-082 is the paired baseline; the decision metric is the large-gallery
evaluation on the same two validation participants.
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
MODEL_KWARGS = '{"F1": 64, "D": 4, "F2": 256}'


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-084" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "90", "--patience", "90",
        "--model-seed", "34", "--data-seed", "33", "--split-seed", "37",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--exclude-validation-manifest", str(NB074_MANIFEST),
        "--manifest-reference", str(NB076_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-084",
        "--design-baseline", "NB-082 wide EEGNet F1=32/D=4/F2=128, 90 epochs (cell 5)",
        "--changed-factor", "EEGNet width F1=64, D=4, F2=256 (about 1.26M parameters) instead of F1=32, D=4, F2=128 (617k)",
        *extra,
    ]
    main()
