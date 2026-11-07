"""NB-083: final-model training of the NB-082 recipe for sealed packaging.

Identical to NB-082 (wide EEGNet F1=32, D=4, F2=128; stock ClipLoss;
normalization then 24/120 mask; 90 epochs x 10 window-hours; batch 64;
patience 90; batch-rank selection) except ``--final-all-participants``: one
of the two reserved test participants joins training (17 training
participants; NeuralBench needs a non-empty test cell, so the other stays
reserved).  Validation participants (/13, /20) and the 200-image validation
gallery are unchanged, so LG-082 is the paired 16-participant reference.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb082 import MODEL_KWARGS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-083" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "90", "--patience", "90",
        "--model-seed", "34", "--data-seed", "33", "--split-seed", "37",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--exclude-validation-manifest", str(NB074_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--final-all-participants",
        "--experiment-id", "NB-083",
        "--design-baseline", "NB-082 wide EEGNet, 90 epochs, 16 training participants (cell 5)",
        "--changed-factor", "move one reserved test participant into training (17 training participants); validation cell and all other settings unchanged",
        *extra,
    ]
    main()
