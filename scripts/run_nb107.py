"""NB-107: double the EEGNet width once more (F1=256, D=4, F2=1024), random initialization.

Identical to NB-105 (NB-084 recipe: fifth strict cell, 16 training
participants, model seed 34, data seed 33, split seed 37, stock ClipLoss,
normalization then 24/120 mask, 90 epochs, batch 64) except the width.
NB-105 (F1=128) cleared its screen at +0.0072 held-out invNR over F1=64.

Paired baseline: the NB-105 epoch 30-89 average (LG-105), so average against
average with no selection confound, on ``test_held_4rep``.  Clears at invNR
>= +0.003 with the 95% interval above zero; reject at <= 0; in between,
width has saturated at F1=128.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb084 import NB076_MANIFEST
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
MODEL_KWARGS = '{"F1": 256, "D": 4, "F2": 1024}'


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-107" / stamp)]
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
        "--experiment-id", "NB-107",
        "--design-baseline", "NB-105 EEGNet F1=128/D=4/F2=512, random init, 90 epochs (cell 5)",
        "--changed-factor", "EEGNet width F1=256, D=4, F2=1024 instead of F1=128, D=4, F2=512",
        *extra,
    ]
    main()
