"""NB-079 (stage B): NB-084 fine-tuned from the Gifford-pretrained network.

Identical to NB-084 (cell 5, 16 training participants, F1=64/D=4/F2=256,
model seed 34, data seed 33, stock ClipLoss, normalization then 24/120 mask,
90 epochs x 10 window-hours, batch 64, patience 90, batch-rank selection)
except initialization: the network starts from stage A's
``final-training.ckpt`` (``results/NB-079P/<stamp>/runs/<uid>/``).  The newest
completed NB-079P run is used unless ``--init-checkpoint`` is given.  The
optimizer and schedule start fresh.  LG-084 is the paired baseline.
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
    for run in sorted((REPO / "results" / "NB-079P").glob("2*"), reverse=True):
        status = run / "status.json"
        if status.is_file() and json.loads(status.read_text(encoding="utf-8")).get("status") == "completed":
            found = sorted(run.glob("runs/*/final-training.ckpt"))
            if len(found) == 1:
                return found[0]
    raise SystemExit("No completed NB-079P run with final-training.ckpt; run scripts/run_nb079p.py first")


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(latest_pretraining_checkpoint())]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-079" / stamp)]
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
        "--experiment-id", "NB-079",
        "--design-baseline", "NB-084 wide EEGNet F1=64/D=4/F2=256, random initialization (cell 5)",
        "--changed-factor", "initialize from the NB-079P Gifford2022Large-pretrained network (final-training.ckpt)",
        *extra,
    ]
    main()
