"""NB-087: NB-079 with Gifford2022Large kept in the training mix during fine-tuning.

Identical to NB-079 (cell 5; F1=64/D=4/F2=256; initialized from the NB-079P
Gifford-pretrained ``final-training.ckpt``; model seed 34, data seed 33;
stock ClipLoss; normalization then 24/120 mask; 90 epochs x 10 window-hours;
batch 64; patience 90; batch-rank selection) except the training set:

* 16 Xu2025 participants x Xu2025 training images (1,055,583 windows, as in NB-079), plus
* 10 Gifford participants x Gifford training images (660,319 windows, the NB-079P cell),

sampled together (natural proportions, about 62% Xu2025).  Validation
(Xu2025 /13, /20 x 200 cell-5 images) and test are unchanged.  Prepared by
``scripts/prepare_nb087.py``; this launcher refuses prep files whose hashes
differ from the prep audit.  Evaluate with ``large_gallery_eval.py
--config-from`` an NB-079 checkpoint (Xu2025-only data configuration).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb084 import MODEL_KWARGS
from run_nb017 import main


REPO = Path(__file__).resolve().parents[1]
PREP = REPO / "results" / "NB-087" / "prep"
PRETRAINED = (
    REPO / "results" / "NB-079P" / "20261108T141832866830Z" / "runs"
    / "nb-079p-2432fc07bf0aa1476bcb" / "final-training.ckpt"
)


def _verified_prep() -> tuple[Path, Path]:
    audit = json.loads((PREP / "audit.json").read_text(encoding="utf-8"))
    manifest, config = PREP / "joint-manifest.json", PREP / "joint-source-config.yaml"
    for path, key in ((manifest, "manifest_sha256"), (config, "source_config_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != audit[key]:
            raise SystemExit(f"{path.name} does not match the prep audit; rerun scripts/prepare_nb087.py")
    return manifest, config


if __name__ == "__main__":
    manifest, config = _verified_prep()
    extra = list(sys.argv[1:])
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(PRETRAINED)]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / "NB-087" / stamp)]
    sys.argv = [
        sys.argv[0], "--epochs", "90", "--patience", "90",
        "--model-seed", "34", "--data-seed", "33",
        "--manifest-file", str(manifest),
        "--source-config", str(config),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", "NB-087",
        "--design-baseline", "NB-079 Gifford-pretrained wide EEGNet fine-tuned on Xu2025 only (cell 5)",
        "--changed-factor", "fine-tune on Xu2025 cell-5 training data plus the NB-079P Gifford training cell, mixed",
        *extra,
    ]
    main()
