"""NB-088: the NB-079 recipe plus training augmentation and DINOv2 soft targets (the stack).

Identical to NB-079 (cell 5, 16 training participants, F1=64/D=4/F2=256,
initialized from the NB-079P Gifford-pretrained ``final-training.ckpt``,
model seed 34, data seed 33, stock ClipLoss, normalization then 24/120 mask,
90 epochs x 10 window-hours, batch 64, patience 90) plus two training-only
changes, stacked so their sum can clear the detection bar:

* ``--augment-max-shift 3 --augment-noise-std 0.1``: per-example random time
  shift of up to 3 samples (25 ms at 120 Hz), edge-replicated, then Gaussian
  noise at 10% of each channel's standard deviation;
* ``--soft-target-weight 0.5 --soft-target-temperature 0.085``: an auxiliary
  KL term toward DINOv2-neighbour soft labels over the 16,340 training-image
  targets.  At weight 1 its gradient is about 1.15x the ClipLoss gradient
  (measured on NB-079 predictions), so 0.5 makes it a strong secondary term.

``run_nb089.py`` is the soft-targets-only arm and ``run_nb090.py`` the
ceiling diagnostic; both reuse :func:`launch`.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import (
    NB051_MANIFEST, NB053_MANIFEST, NB067_MANIFEST, NB068_SOURCE_CONFIG, NB074_MANIFEST,
)
from run_nb084 import MODEL_KWARGS, NB076_MANIFEST
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
PRETRAINED = (
    REPO / "results" / "NB-079P" / "20261108T141832866830Z" / "runs"
    / "nb-079p-2432fc07bf0aa1476bcb" / "final-training.ckpt"
)
GALLERY_TARGETS = REPO / "results" / "gallery" / "xu2025-dinov2-gallery.npz"
AUGMENT = ["--augment-max-shift", "3", "--augment-noise-std", "0.1"]
SOFT = ["--soft-target-weight", "0.5", "--soft-target-temperature", "0.085", "--gallery-targets", str(GALLERY_TARGETS)]
BASELINE = "NB-079 Gifford-pretrained wide EEGNet fine-tuned on Xu2025 cell 5, stock ClipLoss"


def launch(experiment_id: str, changes: list[str], changed_factor: str, split: list[str] | None = None) -> None:
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(PRETRAINED)]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / experiment_id / stamp)]
    if split is None:
        # NB-079's exact cell 5, regenerated and asserted equal to NB-076.
        split = [
            "--split-seed", "37",
            "--exclude-validation-manifest", str(NB053_MANIFEST),
            "--exclude-validation-manifest", str(NB051_MANIFEST),
            "--exclude-validation-manifest", str(NB067_MANIFEST),
            "--exclude-validation-manifest", str(NB074_MANIFEST),
            "--manifest-reference", str(NB076_MANIFEST),
        ]
    sys.argv = [
        sys.argv[0], "--epochs", "90", "--patience", "90",
        "--model-seed", "34", "--data-seed", "33",
        *split,
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        *changes,
        "--experiment-id", experiment_id,
        "--design-baseline", BASELINE,
        "--changed-factor", changed_factor,
        *extra,
    ]
    main()


if __name__ == "__main__":
    launch(
        "NB-088", AUGMENT + SOFT,
        "training augmentation (time shift <=3 samples + 10% noise) and DINOv2 soft-target KL (weight 0.5, T 0.085), stacked",
    )
