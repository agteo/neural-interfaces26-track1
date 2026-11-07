"""NB-076: fifth strict-split replication of the frozen EEGNet baseline."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB053_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-053\20261029T053539967593Z\split-manifest.json")
NB051_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-051\20261029T041248795431Z\split-manifest.json")
NB067_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-067\20261030T103501264828Z\split-manifest.json")
NB074_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-074\20261105T035446648728Z\split-manifest.json")
NB068_SOURCE_CONFIG = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-068\20261030T131918217646Z\runs\nb-068-1195a7bdf460ddacf8b8\config.yaml")


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33", "--split-seed", "37",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--exclude-validation-manifest", str(NB074_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-076",
        "--design-baseline", "NB-074 strict normalized/masked seed-34 EEGNet control",
        "--changed-factor", "change only to an unused fifth joint participant/image validation cell; retain the frozen batch-rank checkpoint-selection policy",
        *sys.argv[1:],
    ]
    main()
