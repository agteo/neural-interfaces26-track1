"""NB-112: NB-079 recipe with blurred-image target augmentation (literature pass: UBP blur prior).

Identical to NB-079 (cell 5, 16 participants, seeds 34/33/37, F1=64/D=4/F2=256
from NB-079P, stock ClipLoss, max lr 1e-4, normalization then 24/120 mask, 90
epochs, batch 64) except that each training window, with probability 0.5,
is trained against the platform extractor's embedding of its image after a
Gaussian blur of sigma 6 px (500 px images; ``results/targets/dinov2-blur6.npz``
from ``scripts/extract_targets.py``; mean cos 0.90 to the sharp target).
Validation and evaluation targets are unchanged (sharp gallery).
UBP (CVPR 2025) LOSO THINGS-EEG2: uniform blur 8.5/26.6 -> 11.2/31.1 Top-1/Top-5.

Rule (fixed before training): NB-112 avg vs NB-079 avg on
``test_held_4rep_T200`` invNR >= +0.002 with the interval above zero and
``test_held_4rep`` point estimate >= -0.002 clears; then E11 + NB-112 is checked.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALT = REPO / "results" / "targets" / "dinov2-blur6.npz"
PROB = "0.5"

if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-112" / stamp)]
    sys.argv = [sys.argv[0], *extra,
                "--alt-targets", str(ALT), "--alt-target-prob", PROB,
                "--gallery-targets", str(REPO / "results" / "gallery" / "xu2025-dinov2-gallery.npz"),
                "--experiment-id", "NB-112",
                "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P, stock ClipLoss on the image's own DINOv2 target",
                "--changed-factor", f"with probability {PROB} per training window, target = DINOv2 of the Gaussian-blurred (sigma 6 px) image"]
    import runpy
    runpy.run_path(str(Path(__file__).with_name("run_nb079.py")), run_name="__main__")
