"""NB-094: the NB-079 recipe with batch 256 (256-way ClipLoss) and max learning rate 2e-4.

The 10 window-hour epoch cap is unchanged, so there are about 4x fewer
optimizer steps; the learning rate is raised by sqrt(4)=2 to compensate. This
is one optimization-regime change, not two independent factors. See
``experiments/configs/NB-092.md``; the recipe is ``run_nb088.launch``.
"""

from __future__ import annotations

from run_nb088 import launch

if __name__ == "__main__":
    launch("NB-094", ["--batch-size", "256", "--optimizer-lr", "2e-4", "--scheduler-max-lr", "2e-4"],
           "batch size 256 (256-way ClipLoss) with AdamW and OneCycle max learning rate 2e-4")
