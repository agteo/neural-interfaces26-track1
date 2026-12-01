"""NB-105: double the EEGNet width again (F1=128, D=4, F2=512), random initialization.

Identical to NB-084 (fifth strict cell, 16 training participants, model seed
34, data seed 33, split seed 37, stock ClipLoss, normalization then 24/120
mask, 90 epochs x 10 window-hours, batch 64, patience 90) except the network
width.  Width beyond F1=64 was set aside on the old pooled metric and never
judged on held-out images; re-judged there, the last doubling was the
second-largest gain on record (advisory review pass 3, 2026-11-17).

Paired baseline: NB-084 selected (LG-091B) on ``test_held_4rep`` with
``scripts/lg_heldout.py``, judging the NB-105 epoch 30-89 average.  Clears at
invNR >= +0.004 with the 95% interval above zero; then the wider network
needs its own Gifford stage A and the NB-079 recipe on top, judged against
the NB-079 average at +0.003.  Reject otherwise.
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
MODEL_KWARGS = '{"F1": 128, "D": 4, "F2": 512}'


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-105" / stamp)]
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
        "--experiment-id", "NB-105",
        "--design-baseline", "NB-084 wide EEGNet F1=64/D=4/F2=256, random init, 90 epochs (cell 5)",
        "--changed-factor", "EEGNet width F1=128, D=4, F2=512 instead of F1=64, D=4, F2=256",
        *extra,
    ]
    main()
