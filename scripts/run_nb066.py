"""NB-066: full-gallery validation for an audited NB-065 distillation checkpoint."""

from __future__ import annotations

import sys

from run_nb019 import main


if __name__ == "__main__":
    if "--checkpoint" not in sys.argv:
        raise SystemExit("NB-066 requires --checkpoint <audited-NB065-selected.ckpt>")
    sys.argv = [
        sys.argv[0],
        "--experiment-id", "NB-066",
        "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24",
        *sys.argv[1:],
    ]
    main()
