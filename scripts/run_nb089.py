"""NB-089: the NB-079 recipe plus DINOv2 soft targets only (no augmentation).

The second arm of the NB-088 stack: same as NB-088 without
``--augment-max-shift`` / ``--augment-noise-std``.  See ``run_nb088.py``.
"""

from __future__ import annotations

from run_nb088 import SOFT, launch


if __name__ == "__main__":
    launch("NB-089", SOFT, "DINOv2 soft-target KL (weight 0.5, T 0.085) added to the stock ClipLoss; no augmentation")
