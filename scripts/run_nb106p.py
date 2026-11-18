"""NB-106P (stage A): Gifford2022Large pretraining of the NB-105 wide EEGNet (F1=128, D=4, F2=512).

Identical to NB-079P (same Gifford stage-A split and source config from
``results/NB-079P/prep/``, 60 epochs, model seed 34, data seed 33,
normalization then 24/120 mask, stock ClipLoss) except the network width,
which NB-105 cleared on held-out images (+0.0072 vs NB-084).  Stage B is
``scripts/run_nb106.py``.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb105 import MODEL_KWARGS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
PREP = REPO / "results" / "NB-079P" / "prep"


if __name__ == "__main__":
    for required in ("split-manifest.json", "gifford-source-config.yaml", "audit.json"):
        if not (PREP / required).is_file():
            raise SystemExit(f"Missing {PREP / required}; run scripts/prepare_nb079.py first")
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-106P" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "60", "--patience", "60",
        "--model-seed", "34", "--data-seed", "33",
        "--manifest-file", str(PREP / "split-manifest.json"),
        "--source-config", str(PREP / "gifford-source-config.yaml"),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-106P",
        "--design-baseline", "NB-079P: NB-084 network (F1=64) pretrained on Gifford2022Large, 60 epochs",
        "--changed-factor", "network width F1=128, D=4, F2=512 (NB-105) instead of F1=64, D=4, F2=256",
        *extra,
    ]
    main()
