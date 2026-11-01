"""NB-021: full-gallery validation retrieval for NB-020's selected checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB020_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-020\20261027T085929038305Z")
NB020_CHECKPOINT = NB020_ROOT / "runs" / "nb-020-b7c870824ca4a0995a34" / "best.ckpt"


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB020_CHECKPOINT),
        "--experiment-id", "NB-021",
        *sys.argv[1:],
    ]
    main()
