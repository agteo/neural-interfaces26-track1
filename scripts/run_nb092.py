"""NB-092: the NB-079 recipe plus training-only repetition averaging.

With probability 0.5 a training example's EEG is replaced by the mean of k
per-window-standardized repeats of the same (participant, image), itself
included, with k uniform over 2..group size (about 4 repeats per training
image per participant). Otherwise it is the usual single trial, since sealed
queries are single trials. The sampler, and so the order of anchor windows,
is the baseline's. Validation and inference are unchanged.

Revised 2026-11-12: built on NB-093's learning rate (3e-4), which cleared the
bar, so the comparison is against LG-093. See ``experiments/configs/NB-092.md``;
the recipe is ``run_nb088.launch``.
"""

from __future__ import annotations

from run_nb088 import launch

REPEAT_AVERAGE = ["--repeat-average-prob", "0.5", "--repeat-average-max", "8"]
LR_093 = ["--optimizer-lr", "3e-4", "--scheduler-max-lr", "3e-4"]

if __name__ == "__main__":
    launch("NB-092", LR_093 + REPEAT_AVERAGE,
           "NB-093 recipe (max lr 3e-4) plus training-only repetition averaging: p=0.5 mean of k=2..all standardized repeats of the same (participant, image)")
