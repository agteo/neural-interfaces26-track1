"""NB-061: calibrated NB-055-teacher distillation for a seed-34 student."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB026_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-026\20261027T105603524151Z\split-manifest.json")
NB055_TEACHER = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-055\20261029T065813057481Z\runs\nb-055-dc693237f89d17e12787\selected.ckpt")

if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33", "--split-seed", "34",
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--distill-teacher-checkpoint", str(NB055_TEACHER), "--distill-weight", "1000", "--distill-temperature", "0.07",
        "--experiment-id", "NB-061", "--design-baseline", "NB-051/NB-052 normalized masked strict EEGNet seed-34 baseline",
        "--changed-factor", "add frozen cross-seed NB-055 teacher batch-target KL self-distillation at NB-060-calibrated weight 1000 and temperature 0.07",
        "--manifest-reference", str(NB026_MANIFEST), *sys.argv[1:],
    ]
    main()
