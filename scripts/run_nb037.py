"""NB-037: validation-only full-gallery retrieval for NB-036's ATCNet checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB036_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-036\20261028T025115405459Z\runs\nb-036-a5a8539a531137f3e6df\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB036_CHECKPOINT),
        "--experiment-id", "NB-037",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
