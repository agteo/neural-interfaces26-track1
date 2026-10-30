"""NB-064: full-gallery validation for an audited NB-063 control checkpoint."""

from __future__ import annotations

import sys

from run_nb019 import main


if __name__ == "__main__":
    if "--checkpoint" not in sys.argv:
        raise SystemExit("NB-064 requires --checkpoint <audited-NB063-selected.ckpt>")
    sys.argv = [
        sys.argv[0],
        "--experiment-id", "NB-064",
        "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
