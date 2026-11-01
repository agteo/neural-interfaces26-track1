"""NB-035: explicit 120-sample ATCNet architecture viability check.

NB-034 showed that ATCNet's long-window defaults silently shrink for the
one-second Track 1 input. This launcher specifies a feasible short-window
architecture instead of allowing that auto-scaling.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from run_nb017 import main


NB018_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-018\20261027T080236657268Z\split-manifest.json"
)

# min input length = (n_windows + ((kernel - 1) * 2**(depth - 1) + 1) - 1)
#                    * pool_1 * pool_2 = (3 + 5 - 1) * 4 * 4 = 112 samples.
# The task has 120 samples, so this recipe cannot trigger ATCNet auto-scaling.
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
        "--epochs", "3",
        "--model-seed", "33",
        "--data-seed", "33",
        "--split-seed", "33",
        "--brain-model-name", "ATCNet",
        "--brain-model-kwargs", json.dumps(ATCNET_120S),
        "--pre-stimulus-mask-samples", "24",
        "--experiment-id", "NB-035",
        "--design-baseline", "NB-034 auto-scaled ATCNet technical smoke",
        "--changed-factor", "explicit 120-sample ATCNet architecture; retain fixed 24/120 pre-stimulus mask",
        "--manifest-reference", str(NB018_MANIFEST),
        *sys.argv[1:],
    ]
    main()
