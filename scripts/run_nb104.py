"""NB-104: the NB-079 recipe with EEGNet dropout 0.0 instead of the default 0.25.

Identical to NB-079 (cell 5, 16 training participants, F1=64/D=4/F2=256,
initialized from the same NB-079P Gifford-pretrained ``final-training.ckpt``,
model seed 34, data seed 33, stock ClipLoss, max learning rate 1e-4,
normalization then 24/120 mask, 90 epochs x 10 window-hours, batch 64,
patience 90) except ``drop_prob=0.0``.  Dropout has no weights, so the
pretrained network still loads strictly.

Why: every regularizer tested hurt held-out images (NB-100 dropout 0.5: invNR
-0.0035 [-0.0054, -0.0016]) while capacity and data helped, which points to
under-fitting; the opposite direction was never run (advisory review pass 3,
2026-11-17).  Paired baseline: the NB-079 epoch 30-89 average (LG-091A) on
``test_held_4rep`` with ``scripts/lg_heldout.py``.  Clears at invNR >= +0.003
with the 95% interval above zero; reject at <= 0; in between, ensemble member
only.  Top-5 is not used.

Dropout is inactive at inference, so a packaged model can omit ``drop_prob``.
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
MODEL_KWARGS = '{"F1": 64, "D": 4, "F2": 256, "drop_prob": 0.0}'
# The exact pretrained network NB-079 started from.
NB079P_CHECKPOINT = REPO / "results" / "NB-079P" / "20261108T141832866830Z" / "runs" / "nb-079p-2432fc07bf0aa1476bcb" / "final-training.ckpt"


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        if not NB079P_CHECKPOINT.is_file():
            raise SystemExit(f"Missing NB-079P checkpoint: {NB079P_CHECKPOINT}")
        extra += ["--init-checkpoint", str(NB079P_CHECKPOINT)]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-104" / stamp)]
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
        "--experiment-id", "NB-104",
        "--design-baseline", "NB-079 wide EEGNet F1=64/D=4/F2=256 from the NB-079P Gifford-pretrained network",
        "--changed-factor", "EEGNet drop_prob 0.0 instead of the default 0.25",
        *extra,
    ]
    main()
