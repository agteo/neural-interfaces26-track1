"""NB-018: 30-epoch joint participant-and-image-held-out EEGNet confirmation.

This distinct launcher preserves NB-017's deterministic split and all its
controls, but gives a fresh OneCycle schedule 30 epochs to learn. Review the
validation curve after epoch 20; do not use the reserved test partition.
"""

from __future__ import annotations

import sys

from run_nb017 import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--epochs", "30", "--model-seed", "33", "--experiment-id", "NB-018", *sys.argv[1:]]
    main()
