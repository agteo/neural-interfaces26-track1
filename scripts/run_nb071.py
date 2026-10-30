"""NB-071: third-split full-gallery validation of an NB-069 student."""
from __future__ import annotations
import sys
from run_nb019 import main

if __name__ == "__main__":
    if "--checkpoint" not in sys.argv:
        raise SystemExit("NB-071 requires --checkpoint <NB069-selected.ckpt>")
    sys.argv = [sys.argv[0], "--experiment-id", "NB-071", "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24", *sys.argv[1:]]
    main()
