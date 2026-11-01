"""NB-054: strict full-gallery validation for NB-053's normalized checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB053_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-053\20261029T053539967593Z\runs\nb-053-c960494baabb05135279\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB053_CHECKPOINT),
        "--experiment-id", "NB-054",
        "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
