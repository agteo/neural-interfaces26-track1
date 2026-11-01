"""NB-048: fresh, low-learning-rate BENDR LoRA stability correction."""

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
        "--optimizer-lr", "1e-5",
        "--scheduler-max-lr", "1e-5",
        "--abort-on-nonfinite",
        "--experiment-id", "NB-048",
        "--design-baseline", "NB-047 divergent BENDR-LoRA run; retain NB-039 7.00% masked EEGNet as quality baseline",
        "--changed-factor", "reduce BENDR LoRA AdamW and OneCycle maximum learning rates from 5e-4 to 1e-5; abort immediately on non-finite training loss",
        "--manifest-reference", str(NB026_MANIFEST),
        *sys.argv[1:],
    ]
    main()
