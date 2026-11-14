"""NB-101 (stage B): the NB-079 recipe fine-tuned from NB-101P instead of NB-079P.

Identical to NB-079 (cell 5, 16 Xu2025 training participants, F1=64/D=4/F2=256,
model seed 34, data seed 33, stock ClipLoss, max learning rate 1e-4,
normalization then 24/120 mask, 90 epochs, batch 64, patience 90) except
initialization: the network starts from the newest completed NB-101P
``final-training.ckpt`` (Gifford2022Large + THINGS-EEG1 pretraining) unless
``--init-checkpoint`` is given.  The optimizer and schedule start fresh.

Paired baseline: the NB-079 epoch 30-89 average (LG-091A), judged on held-out
images with ``scripts/lg_heldout.py``.  Plan and rules:
``experiments/configs/NB-101.md``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb084 import MODEL_KWARGS, NB076_MANIFEST
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]


def latest_pretraining_checkpoint() -> Path:
    for run in sorted((REPO / "results" / "NB-101P").glob("2*"), reverse=True):
        status = run / "status.json"
        if status.is_file() and json.loads(status.read_text(encoding="utf-8")).get("status") == "completed":
            found = sorted(run.glob("runs/*/final-training.ckpt"))
            if len(found) == 1:
                return found[0]
    raise SystemExit("No completed NB-101P run with final-training.ckpt; run scripts/run_nb101p.py first")


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(latest_pretraining_checkpoint())]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-101" / stamp)]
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
        "--experiment-id", "NB-101",
        "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P (Gifford2022Large pretraining)",
        "--changed-factor", "initialize from NB-101P (Gifford2022Large + THINGS-EEG1 pretraining) instead of NB-079P",
        *extra,
    ]
    main()
