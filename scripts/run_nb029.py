"""NB-029: validation-only full retrieval for NB-028's selected checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB028_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-028\20261027T140748966511Z")
NB028_CHECKPOINT = NB028_ROOT / "runs" / "nb-028-f307e95c2f19b4fb68a0" / "best.ckpt"


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB028_CHECKPOINT),
        "--experiment-id", "NB-029",
        *sys.argv[1:],
    ]
    main()
