"""NB-046: BENDR input-contract and real-update diagnostic on the strict split.

This is deliberately not a retrieval-quality run. It makes the pretrained
BENDR path load its weights, apply its 32-to-19 channel adapter, process the
model preset's 256 Hz one-second window, and complete one bounded train and
validation cycle. The retained full-state checkpoint supports a safe retry of
the same diagnostic if Windows interrupts it.
"""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB026_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-026\20261027T105603524151Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "1",
        "--limit-train-batches", "1",
        "--limit-val-batches", "1",
        "--model-seed", "34",
        "--data-seed", "33",
        "--split-seed", "34",
        "--model-preset", "bendr",
        "--experiment-id", "NB-046",
        "--design-baseline", "NB-039 promoted masked EEGNet strict split-seed-34 baseline",
        "--changed-factor", "BENDR pretrained preset: 256 Hz one-second EEG input, learned 32-to-19 channel adapter, and linear retrieval probe; one-batch compatibility diagnostic only",
        "--manifest-reference", str(NB026_MANIFEST),
        *sys.argv[1:],
    ]
    main()
