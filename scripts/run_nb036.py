"""NB-036: 30-epoch confirmation of the explicit 120-sample ATCNet recipe.

NB-035 established that this deliberate short-window ATCNet configuration
trains without NeuralBench's automatic long-window architecture rescaling.
This launcher changes only the training budget from that three-epoch smoke run
to the strict 30-epoch comparison budget. It retains full state checkpoints
and supports same-artifact safe resumption through run_nb017.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from run_nb017 import main


NB018_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z\split-manifest.json"
)

# Minimum input length: (3 + ((3 - 1) * 2**(2 - 1) + 1) - 1) * 4 * 4 = 112.
# The strict task input has 120 samples, so this recipe must not auto-scale.
ATCNET_120S = {
    "conv_block_n_filters": 32,
    "conv_block_kernel_length_1": 24,
    "conv_block_kernel_length_2": 8,
    "conv_block_pool_size_1": 4,
    "conv_block_pool_size_2": 4,
    "conv_block_depth_mult": 2,
    "conv_block_dropout": 0.3,
    "n_windows": 3,
    "head_dim": 16,
    "num_heads": 2,
    "att_drop_prob": 0.3,
    "tcn_depth": 2,
    "tcn_kernel_size": 3,
    "tcn_drop_prob": 0.3,
    "concat": False,
    "max_norm_const": 0.25,
}


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "30",
        "--model-seed", "33",
        "--data-seed", "33",
        "--split-seed", "33",
        "--brain-model-name", "ATCNet",
        "--brain-model-kwargs", json.dumps(ATCNET_120S),
        "--pre-stimulus-mask-samples", "24",
        "--experiment-id", "NB-036",
        "--design-baseline", "NB-035 explicit 120-sample ATCNet viability smoke",
        "--changed-factor", "extend the validated explicit 120-sample ATCNet recipe from 3 to 30 epochs",
        "--manifest-reference", str(NB018_MANIFEST),
        *sys.argv[1:],
    ]
    main()
