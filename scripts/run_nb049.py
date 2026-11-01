"""NB-049: strict full-gallery validation of the stable NB-048 BENDR-LoRA checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB048_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-048\20261028T133141169414Z\runs\nb-048-c9da57f8bb18ae30eeae\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB048_CHECKPOINT),
        "--experiment-id", "NB-049",
        "--pre-stimulus-mask-samples", "51",
        "--expected-time-samples", "256",
        *sys.argv[1:],
    ]
    main()
