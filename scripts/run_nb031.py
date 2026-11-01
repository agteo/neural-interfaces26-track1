"""NB-031: validation-only retrieval for NB-030's pre-stimulus-mask checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB030_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-030\20261027T145934378769Z")
NB030_CHECKPOINT = NB030_ROOT / "runs" / "nb-030-ca4f468a65cb3565e620" / "best.ckpt"


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB030_CHECKPOINT),
        "--experiment-id", "NB-031",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
