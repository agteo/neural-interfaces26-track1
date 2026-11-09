"""NB-085: final-model training of the NB-079 recipe for sealed packaging.

Identical to NB-079 (F1=64, D=4, F2=256, initialized from the NB-079P
Gifford2022Large-pretrained ``final-training.ckpt``; stock ClipLoss;
normalization then 24/120 mask; 90 epochs x 10 window-hours; batch 64;
patience 90; batch-rank selection) except ``--final-all-participants``: one
of the two reserved test participants joins training (17 training
participants; NeuralBench needs a non-empty test cell, so the other stays
reserved).  Validation participants (/13, /20) and the 200-image validation
gallery are unchanged, so LG-079 is the paired 16-participant reference.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb084 import MODEL_KWARGS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
PRETRAINED = (
    REPO / "results" / "NB-079P" / "20261108T141832866830Z" / "runs"
    / "nb-079p-2432fc07bf0aa1476bcb" / "final-training.ckpt"
)


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(PRETRAINED)]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-085" / stamp)]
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
        "--experiment-id", "NB-085",
        "--design-baseline", "NB-079 Gifford-pretrained wide EEGNet, 16 training participants (cell 5)",
        "--changed-factor", "move one reserved test participant into training (17 training participants); validation cell, pretrained initialization and all other settings unchanged",
        *extra,
    ]
    main()
