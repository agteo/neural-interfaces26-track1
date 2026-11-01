"""NB-023: full-gallery validation retrieval for NB-022's selected checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB022_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-022\20261027T093548107520Z")
NB022_CHECKPOINT = NB022_ROOT / "runs" / "nb-022-d58a670b8cb5b6620b7c" / "best.ckpt"


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB022_CHECKPOINT),
        "--experiment-id", "NB-023",
        *sys.argv[1:],
    ]
    main()
