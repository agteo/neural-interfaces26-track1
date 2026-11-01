"""NB-034: short, strict architecture viability check for ATCNet.

This is not an early performance gate. It verifies that a convolutional
spatial-temporal-attention encoder can train on the fixed 32-by-120 EEG window,
retain full resume state, and fit the local GPU/RAM budget. If technically
viable, a separate fresh 30-epoch run will judge its retrieval performance.
"""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB018_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "3",
        "--model-seed", "33",
        "--data-seed", "33",
        "--split-seed", "33",
        "--brain-model-name", "ATCNet",
        "--pre-stimulus-mask-samples", "24",
        "--experiment-id", "NB-034",
        "--design-baseline", "NB-033 strict pre-stimulus-masked EEGNet evidence",
        "--changed-factor", "replace EEGNet with ATCNet; retain fixed 24/120 pre-stimulus mask",
        "--manifest-reference", str(NB018_MANIFEST),
        *sys.argv[1:],
    ]
    main()
