"""NB-093: the NB-079 recipe with max learning rate 3e-4 instead of 1e-4.

AdamW's base rate and the OneCycle maximum both move to 3e-4; the OneCycle
shape, weight decay and everything else are unchanged. See
``experiments/configs/NB-092.md``; the recipe is ``run_nb088.launch``.
"""

from __future__ import annotations

from run_nb088 import launch

if __name__ == "__main__":
    launch("NB-093", ["--optimizer-lr", "3e-4", "--scheduler-max-lr", "3e-4"],
           "AdamW and OneCycle max learning rate 3e-4 instead of 1e-4")
