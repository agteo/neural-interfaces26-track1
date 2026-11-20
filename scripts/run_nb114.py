"""NB-114: NB-079 recipe with cross-participant batches (literature pass: SCORE-style multi-positive).

Identical to NB-079 (cell 5, 16 participants, seeds 34/33/37, F1=64/D=4/F2=256
from NB-079P, stock ClipLoss scoring, max lr 1e-4, normalization then 24/120 mask,
90 epochs, batch 64, same number of batches per epoch) except:

- each training batch holds 32 images x 2 windows, the two windows of an image
  from two different participants (``--cross-subject-k 2``);
- the image loss uses the stock ClipLoss scores (norm y, fixed unit scale) against
  the batch's 32 unique image targets, so a repeat of an image is not a negative;
- plus 0.5 x a cross-participant term: each window's prediction must retrieve the
  other participant's prediction of the same image among the batch's 64 predictions.

Validation loader and evaluation are unchanged.

Rule (fixed before training): NB-114 avg vs NB-079 avg on
``test_held_4rep_T200`` invNR >= +0.002 with the interval above zero and
``test_held_4rep`` point estimate >= -0.002 clears; then E11 + NB-114 is checked.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
K = "2"
WEIGHT = "0.5"

if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-114" / stamp)]
    sys.argv = [sys.argv[0], *extra,
                "--cross-subject-k", K, "--consistency-weight", WEIGHT,
                "--experiment-id", "NB-114",
                "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P, stock ClipLoss on shuffled batches",
                "--changed-factor", f"cross-participant batches (32 images x {K} participants), each image counted once in the "
                                    f"stock-scored loss, plus {WEIGHT} x cross-participant prediction retrieval"]
    import runpy
    runpy.run_path(str(Path(__file__).with_name("run_nb079.py")), run_name="__main__")
