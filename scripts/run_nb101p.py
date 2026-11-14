"""NB-101P (stage A): pretrain the NB-084 wide EEGNet on Gifford2022Large + THINGS-EEG1.

Identical to NB-079P (F1=64/D=4/F2=256, model seed 34, data seed 33, the 32
Xu2025 electrodes in Xu2025 order, Xu2025 preprocessing, normalization then
24/120 mask, stock ClipLoss, batch 64, max learning rate 1e-4) except the
data: the NB-079P Gifford cell plus THINGS-EEG1 (``scripts/prepare_nb101.py``:
THINGS-EEG2 test concepts and Xu2025 cell-5 validation images removed), and
the budget, 120 epochs instead of 60 because the training set is about 2.7x
larger (about 2.5 passes instead of 3.3).  Validation (Gifford/10 x the 200
test images) is monitoring only, as in NB-079P; stage B (``run_nb101.py``)
initializes from ``final-training.ckpt``.

The first launch builds the THINGS-EEG1 event and EEG caches (CPU, expect
tens of minutes).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import things1_study  # noqa: F401  registers the Things1Derived study
from run_nb084 import MODEL_KWARGS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
PREP = REPO / "results" / "NB-101P" / "prep"


if __name__ == "__main__":
    for required in ("split-manifest.json", "source-config.yaml", "audit.json"):
        if not (PREP / required).is_file():
            raise SystemExit(f"Missing {PREP / required}; run scripts/prepare_nb101.py manifest first")
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-101P" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "120", "--patience", "120",
        "--model-seed", "34", "--data-seed", "33",
        "--manifest-file", str(PREP / "split-manifest.json"),
        "--source-config", str(PREP / "source-config.yaml"),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-101P",
        "--design-baseline", "NB-079P: NB-084 network pretrained on Gifford2022Large (60 epochs)",
        "--changed-factor", "stage A data: Gifford2022Large plus THINGS-EEG1 (new THINGS images; test concepts and cell-5 validation images removed); 120 epochs",
        *extra,
    ]
    main()
