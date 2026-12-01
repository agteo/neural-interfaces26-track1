"""NB-110: the NB-079 recipe with a different model and data seed (35/36 instead of 34/33).

Identical to NB-079 (cell 5, split seed 37, 16 training participants,
F1=64/D=4/F2=256 from NB-079P ``final-training.ckpt``, stock ClipLoss, max
learning rate 1e-4, normalization then 24/120 mask, 90 epochs, batch 64)
except ``--model-seed 35 --data-seed 36``.  Every ensemble member so far
shares seeds 34/33, so seed diversity is untested (review pass 3 caveat).

Rule (fixed before training): E11 + NB-110 average vs E11 on
``test_held_4rep_T200`` invNR >= +0.002 with the 95% interval above zero
replaces the E11 package candidate; otherwise no gain.  NB-110 average vs the
NB-079 average is reported as the seed-to-seed spread.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-110" / stamp)]
    # run_nb079 puts its own arguments first; argparse keeps the last value,
    # so these override its seeds, experiment ID and design text.
    sys.argv = [sys.argv[0], *extra,
                "--model-seed", "35", "--data-seed", "36", "--experiment-id", "NB-110",
                "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P, model seed 34, data seed 33",
                "--changed-factor", "model seed 35 and data seed 36 instead of 34 and 33"]
    import runpy
    runpy.run_path(str(Path(__file__).with_name("run_nb079.py")), run_name="__main__")
