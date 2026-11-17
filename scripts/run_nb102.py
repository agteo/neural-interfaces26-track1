"""NB-102: EEGConformer encoder screen (direction 5: a different encoder family).

Identical to NB-084 (fifth strict cell, 16 training participants, random
initialization, model seed 34, data seed 33, split seed 37, stock ClipLoss,
normalization then 24/120 mask, 90 epochs x 10 window-hours, batch 64,
patience 90) except the brain encoder: braindecode EEGConformer instead of
the wide EEGNet.

Tokenization: the default pooling (75/15) leaves about 2 time tokens on a
120-sample window, so pooling is set to 16/4: 120 - 25 + 1 = 96 conv outputs,
then (96 - 16) / 4 + 1 = 21 tokens for the transformer.

Paired baseline: the NB-084 epoch 30-89 average (LG-091B), judged on held-out
images with ``scripts/lg_heldout.py`` (test_held_4rep).  Clear = invNR
difference >= +0.006 with the 95% interval above zero, and Top-5 and Top-100
not lower.  Anything else is a reject with no retuning.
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
MODEL_KWARGS = '{"pool_time_length": 16, "pool_time_stride": 4}'


if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-102" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "90", "--patience", "90",
        "--model-seed", "34", "--data-seed", "33", "--split-seed", "37",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--exclude-validation-manifest", str(NB074_MANIFEST),
        "--manifest-reference", str(NB076_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--brain-model-name", "EEGConformer",
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-102",
        "--design-baseline", "NB-084 wide EEGNet F1=64/D=4/F2=256, random init, 90 epochs (cell 5)",
        "--changed-factor", "Encoder: braindecode EEGConformer (pool 16/4, about 21 time tokens) instead of EEGNet",
        *extra,
    ]
    main()
