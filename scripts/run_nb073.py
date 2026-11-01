"""NB-073: 63-channel seed-34 frozen-NB-057 teacher distillation."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb015 import main


NB004_SOURCE_CONFIG = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\neuralbench.main.Experiment.run,1"
    r"\seed=33,task_name=image,max_neuro_hours_per_epoch=1,brain_model_output_size=1536,brain_model_config.name=EEGNet,delete_checkpoin...804-7b35b3e4\config.yaml"
)
NB057_TEACHER = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-057\20261029T090135155264Z"
    r"\runs\nb-057-9cb7dafd6a6c56f46de2\best.ckpt"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--experiment-id", "NB-073",
        "--source-config", str(NB004_SOURCE_CONFIG),
        "--expected-source-name", "Gifford2022Large",
        "--model-seed", "34",
        "--data-seed", "34",
        "--epochs", "40",
        "--max-neuro-hours-per-epoch", "10",
        "--per-window-channel-normalize",
        "--pre-stimulus-mask-samples", "24",
        "--expected-time-samples", "120",
        "--distill-teacher-checkpoint", str(NB057_TEACHER),
        "--distill-weight", "1000",
        "--distill-temperature", "0.07",
        *sys.argv[1:],
    ]
    main()
