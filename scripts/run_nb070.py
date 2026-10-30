"""NB-070: third-split full-gallery validation of an NB-068 control."""
from __future__ import annotations
import sys
from run_nb019 import main

if __name__ == "__main__":
    if "--checkpoint" not in sys.argv:
        raise SystemExit("NB-070 requires --checkpoint <NB068-selected.ckpt>")
    sys.argv = [sys.argv[0], "--experiment-id", "NB-070", "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24", *sys.argv[1:]]
    main()
