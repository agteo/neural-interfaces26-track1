"""NB-062: full-gallery retrieval for an explicitly audited NB-061 checkpoint."""
from __future__ import annotations
import sys
from run_nb019 import main

if __name__ == "__main__":
    if "--checkpoint" not in sys.argv:
        raise SystemExit("NB-062 requires --checkpoint <audited-NB061-selected.ckpt>")
    sys.argv = [sys.argv[0], "--experiment-id", "NB-062", "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24", *sys.argv[1:]]
    main()
