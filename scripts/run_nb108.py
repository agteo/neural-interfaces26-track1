"""NB-108: NB-106 (wide EEGNet F1=128/D=4/F2=512 from NB-106P) with max learning rate 3e-4.

Identical to NB-106 except ``--optimizer-lr 3e-4 --scheduler-max-lr 3e-4``
(as NB-093 did for NB-079).  Both components were positive when judged on
a gallery of the 200 held-out test images only ("T200", closer to the sealed
gallery, which holds no training images): NB-106 +0.0039 [+0.0012, +0.0067],
NB-093 +0.0022 [-0.0002, +0.0044] vs the NB-079 average (review pass 4).

Rule vs the NB-079 epoch 30-89 average: clears at ``test_held_4rep`` invNR
>= +0.003 with the 95% interval above zero, or T200 invNR >= +0.004 with the
interval above zero and full-gallery invNR >= 0.  Reject if both are <= 0.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb084 import NB076_MANIFEST
from run_nb105 import MODEL_KWARGS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]


def latest_pretraining_checkpoint() -> Path:
    for run in sorted((REPO / "results" / "NB-106P").glob("2*"), reverse=True):
        status = run / "status.json"
        if status.is_file() and json.loads(status.read_text(encoding="utf-8")).get("status") == "completed":
            found = sorted(run.glob("runs/*/final-training.ckpt"))
            if len(found) == 1:
                return found[0]
    raise SystemExit("No completed NB-106P run with final-training.ckpt; run scripts/run_nb106p.py first")


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(latest_pretraining_checkpoint())]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-108" / stamp)]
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
        "--optimizer-lr", "3e-4", "--scheduler-max-lr", "3e-4",
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-108",
        "--design-baseline", "NB-106: wide EEGNet fine-tuned from NB-106P, max learning rate 1e-4",
        "--changed-factor", "max learning rate 3e-4 (optimizer and OneCycle) instead of 1e-4",
        *extra,
    ]
    main()
