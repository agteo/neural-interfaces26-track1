"""NB-042: validation-only full-gallery retrieval for NB-041."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB041_CHECKPOINT = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-041\20261028T054840696780Z\runs\nb-041-5e13373a2992c2fae3d5\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--checkpoint", str(NB041_CHECKPOINT),
        "--experiment-id", "NB-042",
        "--pre-stimulus-mask-samples", "24",
        "--subject-adversary-hidden-width", "128",
        *sys.argv[1:],
    ]
    main()
