"""NB-028: model-seed-34 replication of NB-026's second strict split."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB026_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-026\20261027T105603524151Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33",
        "--split-seed", "34", "--experiment-id", "NB-028",
        "--manifest-reference", str(NB026_MANIFEST), *sys.argv[1:],
    ]
    main()
