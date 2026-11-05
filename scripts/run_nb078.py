"""NB-078: final-model training for sealed-compatible 32-channel packaging.

Identical to NB-076 (fifth strict cell, split seed 37, model seed 34, data seed
33, normalization then 24/120 mask, 30 epochs x 10 window-hours, batch-rank
checkpoint selection) except that the two would-be test participants join
training.  Validation participants (/13, /20) and the 200-image gallery are
unchanged, so NB-077's 5.00% is the paired 16-participant reference.
"""

from __future__ import annotations

import sys

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb017 import main


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33", "--split-seed", "37",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--exclude-validation-manifest", str(NB074_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--final-all-participants",
        "--experiment-id", "NB-078",
        "--design-baseline", "NB-076 strict normalized/masked seed-34 EEGNet",
        "--changed-factor", "move one reserved test participant into training (19 train participants; the other stays reserved); validation cell and all other settings unchanged",
        *sys.argv[1:],
    ]
    main()
