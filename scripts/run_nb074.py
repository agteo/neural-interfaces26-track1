"""NB-074: fourth-split EEGNet checkpoint-candidate generation.

This training run retains the epoch-aligned full-state candidates needed for a
separate, blind comparison of checkpoint-selection policies. It deliberately
does not load or score the reserved test partition.
"""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB053_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-053\20261029T053539967593Z\split-manifest.json")
NB051_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-051\20261029T041248795431Z\split-manifest.json")
NB067_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-067\20261030T103501264828Z\split-manifest.json")
NB068_SOURCE_CONFIG = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-068\20261030T131918217646Z\runs\nb-068-1195a7bdf460ddacf8b8\config.yaml")


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33", "--split-seed", "36",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--exclude-validation-manifest", str(NB067_MANIFEST),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-074",
        "--design-baseline", "NB-068 strict normalized/masked seed-34 EEGNet control",
        "--changed-factor", "use a fresh fourth joint participant/image split and retain every epoch-aligned candidate for a separately predeclared checkpoint-selection comparison",
        *sys.argv[1:],
    ]
    main()
