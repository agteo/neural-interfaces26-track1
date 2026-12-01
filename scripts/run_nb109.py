"""NB-109: the NB-079 recipe plus a centered-cosine regression auxiliary (direction 4).

Identical to NB-079 (cell 5, 16 Xu2025 training participants, F1=64/D=4/F2=256,
initialized from NB-079P ``final-training.ckpt``, seeds 34/33/37, stock
ClipLoss, max learning rate 1e-4, normalization then 24/120 mask, 90 epochs,
batch 64) plus ``--regression-weight 1.0``: mean(1 - cos(pred,
normalize(target) - mean training target)).  At initialization the term is
about 1 against a ClipLoss of about 4.2, so it is about a quarter of the loss
(review pass 4, third route; low prior).

Rule vs the NB-079 epoch 30-89 average (LG-091A): clears at
``test_held_4rep`` invNR >= +0.003 with the 95% interval above zero, or
``test_held_4rep_T200`` invNR >= +0.004 with the interval above zero and
full-gallery invNR >= 0; reject if both are <= 0.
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
from run_nb088 import GALLERY_TARGETS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    for required in (NB079P_CHECKPOINT, GALLERY_TARGETS):
        if not required.is_file():
            raise SystemExit(f"Missing {required}")
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(NB079P_CHECKPOINT)]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-109" / stamp)]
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
        "--regression-weight", "1.0", "--gallery-targets", str(GALLERY_TARGETS),
        "--experiment-id", "NB-109",
        "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P (Gifford2022Large pretraining), judged as its epoch 30-89 average",
        "--changed-factor", "add centered-cosine regression auxiliary, weight 1.0: 1 - cos(pred, normalize(target) - mean training target)",
        *extra,
    ]
    main()
