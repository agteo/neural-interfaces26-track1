"""NB-077: full-gallery validation for an NB-076 selected checkpoint."""

from __future__ import annotations

import sys

from run_nb019 import main


if __name__ == "__main__":
    if "--checkpoint" not in sys.argv:
        raise SystemExit("NB-077 requires --checkpoint <NB076-selected.ckpt>")
    sys.argv = [
        sys.argv[0], "--experiment-id", "NB-077", "--partition", "validation",
        "--per-window-channel-normalize", "--pre-stimulus-mask-samples", "24", *sys.argv[1:],
    ]
    main()
