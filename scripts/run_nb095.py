"""NB-095: NB-092 (NB-093 recipe plus repetition averaging) with max learning rate 6e-4.

AdamW's base rate and the OneCycle maximum both move from 3e-4 to 6e-4, the
next step on the lever NB-093 found. It is stacked on NB-092's training-only
repetition averaging (p=0.5 mean of k=2..all standardized repeats of the same
(participant, image)), which gave Top-100 +90 [+11, +169] and invNR +0.0006
[-0.0001, +0.0012] against LG-093: a provisional gain, short of the full bar.
Judged against LG-093 (and LG-092) by the same rules. See
``experiments/configs/NB-092.md``; the recipe is ``run_nb088.launch``.
"""

from __future__ import annotations

from run_nb088 import launch
from run_nb092 import REPEAT_AVERAGE

LR_095 = ["--optimizer-lr", "6e-4", "--scheduler-max-lr", "6e-4"]

if __name__ == "__main__":
    launch("NB-095", LR_095 + REPEAT_AVERAGE,
           "NB-092 recipe (repetition averaging) with AdamW and OneCycle max learning rate 6e-4 instead of 3e-4")
