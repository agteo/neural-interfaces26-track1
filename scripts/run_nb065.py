"""NB-065: first-split seed-34 calibrated NB-053-teacher distillation."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB018_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z\split-manifest.json"
)
NB053_TEACHER = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-053\20261029T053539967593Z\runs\nb-053-c960494baabb05135279\selected.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "30",
        "--model-seed", "34",
        "--data-seed", "33",
        "--split-seed", "33",
        "--pre-stimulus-mask-samples", "24",
        "--per-window-channel-normalize",
        "--distill-teacher-checkpoint", str(NB053_TEACHER),
        "--distill-weight", "1000",
        "--distill-temperature", "0.07",
        "--experiment-id", "NB-065",
        "--design-baseline", "NB-063/NB-064 first-split seed-34 normalized/masked strict EEGNet control",
        "--changed-factor", "add frozen cross-seed NB-053 teacher batch-target KL self-distillation at predeclared weight 1000 and temperature 0.07",
        "--manifest-reference", str(NB018_MANIFEST),
        *sys.argv[1:],
    ]
    main()
