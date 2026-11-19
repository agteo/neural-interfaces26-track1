"""NB-113: NB-079 recipe plus a training-only auxiliary head on a shallower DINOv2 layer (literature pass, direction 2).

Identical to NB-079 (cell 5, 16 participants, seeds 34/33/37, F1=64/D=4/F2=256
from NB-079P, stock ClipLoss, max lr 1e-4, normalization then 24/120 mask, 90
epochs, batch 64) except a second linear head (768 -> 1536) on the features
entering EEGNet's final layer, trained with the stock ClipLoss against the
platform extractor's DINOv2-giant hidden state at depth fraction 0.4 (layer
16 of 40, mean over tokens; ``results/targets/dinov2-layer0.4.npz`` from
``scripts/extract_targets.py --layers 0.4``) with weight 0.5. The scored head
and targets (depth 0.6667) are unchanged; the auxiliary head is not packaged
and not used at evaluation. Literature: Shallow Alignment (arXiv 2601.21948)
found DINOv2 layer 16 mean-pooled targets far better than the final layer
for leave-subject-out THINGS-EEG2 retrieval.

Rule (fixed before training): NB-113 avg vs NB-079 avg on
``test_held_4rep_T200`` invNR >= +0.002 with the interval above zero and
``test_held_4rep`` point estimate >= -0.002 clears; then E11 + NB-113 is checked.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AUX = REPO / "results" / "targets" / "dinov2-layer0.4.npz"
WEIGHT = "0.5"

if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-113" / stamp)]
    sys.argv = [sys.argv[0], *extra,
                "--aux-targets", str(AUX), "--aux-weight", WEIGHT,
                "--gallery-targets", str(REPO / "results" / "gallery" / "xu2025-dinov2-gallery.npz"),
                "--experiment-id", "NB-113",
                "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P, stock ClipLoss on the image's own DINOv2 target",
                "--changed-factor", f"training-only auxiliary linear head on final-layer input features, stock ClipLoss vs DINOv2 depth-0.4 targets, weight {WEIGHT}"]
    import runpy
    runpy.run_path(str(Path(__file__).with_name("run_nb079.py")), run_name="__main__")
