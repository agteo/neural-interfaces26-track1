"""NB-094: the NB-092 recipe with batch 256 (256-way ClipLoss) and max learning rate 6e-4.

Revised 2026-11-13, after NB-095 settled the learning rate at 3e-4: the base
is now NB-092 (NB-093's 3e-4 plus training-only repetition averaging, p=0.5,
k=2..8). The 10 window-hour epoch cap is unchanged, so there are about 4x
fewer optimizer steps; the learning rate is raised by sqrt(4)=2, from 3e-4 to
6e-4, to compensate (NB-095 showed 6e-4 trains stably at batch 64). This is
one optimization-regime change, not two independent factors. Judged against
LG-092. See ``experiments/configs/NB-092.md``; the recipe is
``run_nb088.launch``.
"""

from __future__ import annotations

from run_nb088 import launch
from run_nb092 import REPEAT_AVERAGE

BATCH_256 = ["--batch-size", "256", "--optimizer-lr", "6e-4", "--scheduler-max-lr", "6e-4"]

if __name__ == "__main__":
    launch("NB-094", BATCH_256 + REPEAT_AVERAGE,
           "NB-092 recipe (repetition averaging) with batch size 256 (256-way ClipLoss) and AdamW and OneCycle max learning rate 6e-4 (sqrt-scaled from 3e-4)")
