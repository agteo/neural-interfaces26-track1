"""NB-050: submission-compatible, high-exposure 63-channel EEGNet training."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb015 import main


NB004_SOURCE_CONFIG = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\neuralbench.main.Experiment.run,1"
    r"\seed=33,task_name=image,max_neuro_hours_per_epoch=1,brain_model_output_size=1536,brain_model_config.name=EEGNet,delete_checkpoin...804-7b35b3e4\config.yaml"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--experiment-id", "NB-050",
        "--source-config", str(NB004_SOURCE_CONFIG),
        "--expected-source-name", "Gifford2022Large",
        "--model-seed", "33",
        "--data-seed", "33",
        "--epochs", "40",
        "--max-neuro-hours-per-epoch", "10",
        *sys.argv[1:],
    ]
    main()
