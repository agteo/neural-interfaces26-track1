"""NB-111: NB-079 recipe with concept-blended training targets (Fable pass 5, direction 2).

Identical to NB-079 (cell 5, 16 participants, seeds 34/33/37, F1=64/D=4/F2=256
from NB-079P, stock ClipLoss, max lr 1e-4, normalization then 24/120 mask, 90
epochs, batch 64) except that each training window's target is
normalize(0.5*target + 0.5*mean target of its THINGS concept over the
training-split images) (``--concept-blend-alpha 0.5``). Validation and
evaluation are unchanged. Aim: remove within-concept detail EEG cannot
resolve, so the network memorizes less and transfers better to new images.
The 200 held-out test images are THINGS test concepts, absent from training.

Rule (fixed before training): NB-111 avg vs NB-079 avg on
``test_held_4rep_T200`` invNR >= +0.002 with the 95% interval above zero and
``test_held_4rep`` not lower (point estimate >= -0.002) clears; then E11 +
NB-111 is checked. Seen falling with T200 flat = rejected.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONCEPT_METADATA = Path(r"C:\Users\alext\Documents\BCI\data\Gifford2022Large\download\image_metadata.npy")
ALPHA = "0.5"

if __name__ == "__main__":
    extra = list(sys.argv[1:])
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-111" / stamp)]
    sys.argv = [sys.argv[0], *extra,
                "--concept-blend-alpha", ALPHA,
                "--gallery-targets", str(REPO / "results" / "gallery" / "xu2025-dinov2-gallery.npz"),
                "--concept-metadata", str(CONCEPT_METADATA),
                "--experiment-id", "NB-111",
                "--design-baseline", "NB-079: NB-084 network fine-tuned from NB-079P, stock ClipLoss on the image's own DINOv2 target",
                "--changed-factor", f"training targets blended with their THINGS-concept mean, alpha {ALPHA}"]
    import runpy
    runpy.run_path(str(Path(__file__).with_name("run_nb079.py")), run_name="__main__")
