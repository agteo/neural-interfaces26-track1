"""NB-106F: final-model training of the NB-106 recipe (wide EEGNet) for sealed packaging.

Identical to NB-106 (F1=128, D=4, F2=512, initialized from the newest
completed NB-106P Gifford2022Large-pretrained ``final-training.ckpt``; stock
ClipLoss; normalization then 24/120 mask; 90 epochs; batch 64) except
``--final-all-participants``: one reserved test participant joins training
(17 participants), as NB-085 did for NB-079.  Run only if NB-106 clears
(experiments/configs/NB-106.md).  Package the epoch 30-89 average with
``scripts/package_sealed_submission.py``; declare Gifford2022Large.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb105 import MODEL_KWARGS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
from run_nb106 import latest_pretraining_checkpoint


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(latest_pretraining_checkpoint())]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-106F" / stamp)]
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
        "--experiment-id", "NB-106F",
        "--design-baseline", "NB-106 Gifford-pretrained wide EEGNet F1=128/D=4/F2=512, 16 training participants (cell 5)",
        "--changed-factor", "move one reserved test participant into training (17 training participants); validation cell, pretrained initialization and all other settings unchanged",
        *extra,
    ]
    main()
