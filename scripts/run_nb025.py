"""NB-025: full-gallery validation retrieval for NB-024 channel dropout."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB024_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-024\20261027T101901071087Z")
NB024_CHECKPOINT = NB024_ROOT / "runs" / "nb-024-4f0c4262e2cda4d80ece" / "best.ckpt"


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB024_CHECKPOINT),
        "--experiment-id", "NB-025",
        *sys.argv[1:],
    ]
    main()
