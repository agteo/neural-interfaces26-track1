"""NB-041: 30-epoch paired source-side participant-invariance comparison."""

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
        "--epochs", "30",
        "--model-seed", "34",
        "--data-seed", "33",
        "--split-seed", "34",
        "--pre-stimulus-mask-samples", "24",
        "--subject-adversary-strength", "0.01",
        "--subject-adversary-hidden-width", "128",
        "--experiment-id", "NB-041",
        "--design-baseline", "NB-038/NB-039 promoted masked EEGNet strict split-seed-34 baseline",
        "--changed-factor", "add the NB-040-validated training-only source-participant gradient-reversal adversary on the predicted image embedding",
        "--manifest-reference", str(NB026_MANIFEST),
        *sys.argv[1:],
    ]
    main()
