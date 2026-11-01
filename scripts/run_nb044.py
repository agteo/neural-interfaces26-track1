"""NB-044: validation-only full-gallery retrieval for NB-043."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB043_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-043\20261028T095450229635Z\runs\nb-043-12558547a260d62aacee\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB043_CHECKPOINT),
        "--experiment-id", "NB-044",
        "--pre-stimulus-mask-samples", "24",
        "--objective", "multi-positive-infonce",
        "--contrastive-temperature", "0.07",
        *sys.argv[1:],
    ]
    main()
