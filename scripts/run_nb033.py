"""NB-033: full-gallery validation retrieval for the NB-032 mask replication."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB032_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-032\20261027T154109458398Z\runs\nb-032-a4f02545dc14289036b5\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB032_CHECKPOINT),
        "--experiment-id", "NB-033",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
