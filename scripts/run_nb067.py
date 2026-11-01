"""NB-067: third-split seed-33 normalized EEGNet teacher source."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB053_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-053\20261029T053539967593Z\split-manifest.json"
)
NB051_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-051\20261029T041248795431Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "30",
        "--model-seed", "33",
        "--data-seed", "33",
        "--split-seed", "35",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--pre-stimulus-mask-samples", "24",
        "--per-window-channel-normalize",
        "--experiment-id", "NB-067",
        "--design-baseline", "NB-053 normalized/masked strict EEGNet; third predeclared development split teacher",
        "--changed-factor", "use split seed35 while excluding the two earlier validation participant/image cells; no teacher loss",
        *sys.argv[1:],
    ]
    main()
