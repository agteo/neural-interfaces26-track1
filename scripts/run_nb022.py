"""NB-022: seed-35 replication of NB-018's joint-holdout EEGNet run."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB018_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "35", "--experiment-id", "NB-022",
        "--manifest-reference", str(NB018_MANIFEST), *sys.argv[1:],
    ]
    main()
