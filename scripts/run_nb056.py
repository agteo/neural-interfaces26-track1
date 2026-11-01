"""NB-056: strict full-gallery validation for NB-055's seed-control checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB055_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-055\20261029T065813057481Z\runs\nb-055-dc693237f89d17e12787\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB055_CHECKPOINT),
        "--experiment-id", "NB-056",
        "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
