"""NB-047: 30-epoch BENDR LoRA adaptation on the strict masked protocol."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB026_MANIFEST = Path(
    r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-026\20261027T105603524151Z\split-manifest.json"
)


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--epochs", "30",
        "--model-seed", "34",
        "--data-seed", "33",
        "--split-seed", "34",
        "--model-preset", "bendr",
        "--downstream-wrapper", "lora_r4_flatten",
        "--expected-time-samples", "256",
        "--pre-stimulus-mask-samples", "51",
        "--experiment-id", "NB-047",
        "--design-baseline", "NB-039 7.00% masked EEGNet strict split-seed-34 baseline",
        "--changed-factor", "pretrained BENDR with rank-4 LoRA in each contextualizer self-attention module, trainable 32-to-19 channel adapter and retrieval head; preserve the 0.2-second post-preprocessing pre-stimulus zero-mask as 51/256 samples",
        "--manifest-reference", str(NB026_MANIFEST),
        *sys.argv[1:],
    ]
    main()
