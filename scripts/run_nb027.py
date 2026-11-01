"""NB-027: full-gallery validation retrieval for NB-026's second strict split."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB026_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-026\20261027T105603524151Z")
NB026_CHECKPOINT = NB026_ROOT / "runs" / "nb-026-f225398690f83a62fc83" / "best.ckpt"


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--checkpoint", str(NB026_CHECKPOINT), "--experiment-id", "NB-027",
        *sys.argv[1:],
    ]
    main()
