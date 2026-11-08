"""NB-079P (stage A): pretrain the NB-084 wide EEGNet on Gifford2022Large.

Gifford2022Large (THINGS-EEG2, 10 participants, research-grade 63-channel EEG)
shows the same 16,740 THINGS images as Xu2025.  Stage A trains the NB-084
network (F1=64, D=4, F2=256) on the 32 Xu2025 electrodes picked by name in
Xu2025 order, with the Xu2025 preprocessing (120 Hz, -0.2 to 0.8 s, 0.1-75 Hz,
50/60 Hz notch, RobustScaler, clamp 20) and the same normalization, mask, loss,
batch and schedule.  The split (``scripts/prepare_nb079.py``) removes the
Xu2025 cell-5 validation images from training and never trains on the 200
test images.  Validation (Gifford/10 x test images) is monitoring only: stage
B initializes from ``final-training.ckpt``, declared before launch.

Budget: 60 epochs x 10 window-hours, about 3.3 passes over 660,319 windows.
The first launch builds a new 32-channel Gifford EEG cache from the 1000 Hz
recordings (CPU, expect 20-40 minutes, about 7 GB of disk).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb084 import MODEL_KWARGS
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
        extra += ["--output", str(REPO / "results" / "NB-079P" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "60", "--patience", "60",
        "--model-seed", "34", "--data-seed", "33",
        "--manifest-file", str(PREP / "split-manifest.json"),
        "--source-config", str(PREP / "gifford-source-config.yaml"),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-079P",
        "--design-baseline", "random initialization (NB-084 recipe on Xu2025)",
        "--changed-factor", "stage A: train the NB-084 network on Gifford2022Large (10 participants, 32 Xu2025 electrodes, cell-5 held-out images removed)",
        *extra,
    ]
    main()
