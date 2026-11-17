"""NB-103: the NB-079 recipe plus born-again self-distillation from the NB-079 average.

Identical to NB-079 (cell 5, 16 Xu2025 training participants, F1=64/D=4/F2=256,
initialized from the NB-079P Gifford-pretrained ``final-training.ckpt``, model
seed 34, data seed 33, split seed 37, stock ClipLoss, max learning rate 1e-4,
normalization then 24/120 mask, 90 epochs, batch 64, patience 90) except a
frozen teacher: the NB-079 epoch 30-89 average, with batch-target KL
distillation at the NB-060-calibrated weight 1000 and temperature 0.07 (the
setting promoted in NB-062/066/071 on strict cells, never judged on held-out
images).

Paired baseline: the NB-079 epoch 30-89 average (LG-091A) on
``test_held_4rep`` with ``scripts/lg_heldout.py``.  Clears if the NB-103
average's invNR difference is >= +0.003 with the 95% interval above zero;
reject at <= 0; in between, keep only as an ensemble member.  Top-5 is not
used (too clumped on held-out images).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb084 import MODEL_KWARGS, NB076_MANIFEST
from run_nb100 import NB079P_CHECKPOINT
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
NB079_AVERAGE = (REPO / "results" / "NB-079" / "20261109T020014284494Z" / "runs" / "nb-079-584be72222deaa4e05b3"
                 / "averaged-epochs-30-89.ckpt")


if __name__ == "__main__":
    for required in (NB079P_CHECKPOINT, NB079_AVERAGE):
        if not required.is_file():
            raise SystemExit(f"Missing {required}")
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(NB079P_CHECKPOINT)]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-103" / stamp)]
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
        "--distill-teacher-checkpoint", str(NB079_AVERAGE),
        "--distill-weight", "1000", "--distill-temperature", "0.07",
        "--experiment-id", "NB-103",
        "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P (Gifford2022Large pretraining), judged as its epoch 30-89 average",
        "--changed-factor", "add frozen NB-079 epoch 30-89 average teacher, batch-target KL self-distillation, weight 1000, temperature 0.07",
        *extra,
    ]
    main()
