"""NB-059: strict full-gallery evaluation for an explicitly supplied NB-058 checkpoint."""

from __future__ import annotations

import sys

from run_nb019 import main


if __name__ == "__main__":
    if "--checkpoint" not in sys.argv:
        raise SystemExit(
            "NB-059 requires the audited NB-058 selected checkpoint. Example: "
            "python scripts\\run_nb059.py --checkpoint <path-to-selected.ckpt>"
        )
    sys.argv = [
        sys.argv[0],
        "--experiment-id", "NB-059",
        "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
