"""NB-026: EEGNet baseline on a second predeclared strict participant/image split."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB018_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "33", "--data-seed", "33",
        "--split-seed", "34", "--experiment-id", "NB-026",
        "--must-differ-from-manifest", str(NB018_MANIFEST), *sys.argv[1:],
    ]
    main()
