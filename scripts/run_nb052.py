"""NB-052: strict full-gallery validation for NB-051's normalized checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB051_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-051\20261029T041248795431Z\runs\nb-051-8339b615e6116ac09e1f\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB051_CHECKPOINT),
        "--experiment-id", "NB-052",
        "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
