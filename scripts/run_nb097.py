"""NB-097: the NB-084 network with finer time resolution (15 time bins instead of 3).

Identical to NB-084 (cell 5, 16 training participants, F1=64/D=4/F2=256,
random initialization, model seed 34, data seed 33, stock ClipLoss, max
learning rate 1e-4, normalization then 24/120 mask, 90 epochs x 10
window-hours, batch 64, patience 90) except ``pool2_kernel_size=2`` instead
of 8.  The stock network average-pools the 120-sample window by 4 and then
by 8, so its final layer sees 3 time bins of about 267 ms; with the second
pool at 2 it sees 15 bins of about 67 ms.  The final layer grows with it
(1.26M to 5.98M parameters), which is a known confound.

Paired baseline: NB-084 selected (LG-091B), judged on held-out images with
``scripts/lg_heldout.py``.  Plan and rules: ``experiments/configs/NB-097.md``.
The NB-079P pretrained weights do not fit this final layer, so this run
starts from random weights like NB-084.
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
MODEL_KWARGS = '{"F1": 64, "D": 4, "F2": 256, "pool2_kernel_size": 2}'


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-097" / stamp)]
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
        "--experiment-id", "NB-097",
        "--design-baseline", "NB-084 wide EEGNet F1=64/D=4/F2=256, random initialization (cell 5)",
        "--changed-factor", "EEGNet pool2_kernel_size 2 instead of 8: 15 time bins instead of 3 at the final layer (5.98M parameters instead of 1.26M)",
        *extra,
    ]
    main()
