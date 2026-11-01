"""NB-045: normalized two-seed masked-EEGNet ensemble validation retrieval."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb019 import main


NB038_CHECKPOINT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-038\20261028T043948288079Z\runs\nb-038-b92b4a86cecf58eee834\selected.ckpt")
NB032_CHECKPOINT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-032\20261027T154109458398Z\runs\nb-032-a4f02545dc14289036b5\selected.ckpt")


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--checkpoint", str(NB038_CHECKPOINT),
        "--ensemble-checkpoint", str(NB032_CHECKPOINT),
        "--experiment-id", "NB-045", "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
