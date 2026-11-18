"""NB-106 (stage B): the NB-079 recipe on the NB-105 wide EEGNet, fine-tuned from NB-106P.

Identical to NB-079 (cell 5, 16 Xu2025 training participants, model seed 34,
data seed 33, split seed 37, stock ClipLoss, max learning rate 1e-4,
normalization then 24/120 mask, 90 epochs, batch 64, patience 90) except the
network width (F1=128, D=4, F2=512) and initialization: the newest completed
NB-106P ``final-training.ckpt`` unless ``--init-checkpoint`` is given.

Paired baseline: the NB-079 epoch 30-89 average (LG-091A) on
``test_held_4rep``.  Clears at invNR >= +0.003 with the 95% interval above
zero (then the 17-participant final model follows); reject at <= 0; in
between, ensemble member only.  Top-5 is not used.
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
        extra += ["--output", str(REPO / "results" / "NB-106" / stamp)]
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
        "--experiment-id", "NB-106",
        "--design-baseline", "NB-079: NB-084 network (F1=64) fine-tuned from NB-079P, judged as its epoch 30-89 average",
        "--changed-factor", "network width F1=128, D=4, F2=512, initialized from NB-106P (Gifford2022Large pretraining of the wide net)",
        *extra,
    ]
    main()
