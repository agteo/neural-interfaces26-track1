"""NB-096: NB-094 (batch 256, max lr 6e-4, repetition averaging) with averaging probability 0.8.

NB-092's repetition averaging (p=0.5) is the only recent change that moved
the large-gallery result, and only one setting was tried. NB-096 raises the
share of training examples replaced by the mean of k=2..all standardized
repeats of the same (participant, image) from 0.5 to 0.8, keeping 20% single
trials because sealed queries are single trials (D1 showed a model can fit
averaged inputs at the expense of single ones). Built on NB-094's recipe,
which ties NB-092 and trains about 20% faster. Judged against LG-094. See
``experiments/configs/NB-092.md``; the recipe is ``run_nb088.launch``.
"""

from __future__ import annotations

from run_nb088 import launch
from run_nb094 import BATCH_256

REPEAT_AVERAGE_08 = ["--repeat-average-prob", "0.8", "--repeat-average-max", "8"]

if __name__ == "__main__":
    launch("NB-096", BATCH_256 + REPEAT_AVERAGE_08,
           "NB-094 recipe (batch 256, max lr 6e-4) with repetition-averaging probability 0.8 instead of 0.5")
