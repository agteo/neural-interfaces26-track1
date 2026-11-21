"""NB-115: the NB-079 recipe with the Xu2025 ``stim_test`` trials added to training.

Two stages on the ``prepare_nb115.py`` manifests, both otherwise identical to
NB-079 / NB-085 (F1=64/D=4/F2=256 from the NB-079P Gifford-pretrained
``final-training.ckpt``, stock ClipLoss, normalization then 24/120 mask, 90
epochs x 10 window-hours, batch 64, patience 90, batch-rank selection, judged
as the epoch 30-89 weight average):

* ``--stage V`` (validation): cell 5 + training participants x T100a.  Model
  seed 34, data seed 33 (paired with NB-079).  Score on T100b only.
* ``--stage F --seed {34,35,36}`` (final members): NB-085's 17 participants +
  all 200 test images.  Seeds 34/33, 35/36, 36/37 (model/data).  Never
  scorable on held-out test images; they join E11 for the upload.

    python scripts/run_nb115.py --stage V
    python scripts/run_nb115.py --stage F --seed 35

Extra arguments (e.g. ``--resume``) pass through to ``run_nb017.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb076 import NB068_SOURCE_CONFIG
from run_nb084 import MODEL_KWARGS
from run_nb017 import main

REPO = Path(__file__).resolve().parents[1]
PREP = REPO / "results" / "NB-115" / "prep"
PRETRAINED = (
    REPO / "results" / "NB-079P" / "20261108T141832866830Z" / "runs"
    / "nb-079p-2432fc07bf0aa1476bcb" / "final-training.ckpt"
)
DATA_SEED = {34: 33, 35: 36, 36: 37}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("V", "F"), required=True)
    parser.add_argument("--seed", type=int, default=34, choices=sorted(DATA_SEED))
    args, extra = parser.parse_known_args()
    if args.stage == "V" and args.seed != 34:
        raise SystemExit("stage V is paired with NB-079: seed 34 only")

    audit = json.loads((PREP / "audit.json").read_text(encoding="utf-8"))
    manifest = PREP / f"{args.stage}-manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != audit[f"{args.stage}_manifest_sha256"]:
        raise SystemExit(f"{manifest.name} does not match the prep audit; rerun scripts/prepare_nb115.py")

    experiment_id = "NB-115V" if args.stage == "V" else f"NB-115F{args.seed}"
    if "--init-checkpoint" not in extra and "--resume" not in extra:
        extra += ["--init-checkpoint", str(PRETRAINED)]
    if "--output" not in extra and "--resume" not in extra:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        extra += ["--output", str(REPO / "results" / experiment_id / stamp)]
    changed = ("add training participants x T100a stim_test trials (cap per participant-image in manifest)"
               if args.stage == "V" else
               "NB-085 final split plus training participants x all 200 stim_test images (capped)")
    sys.argv = [
        sys.argv[0], "--epochs", "90", "--patience", "90",
        "--model-seed", str(args.seed), "--data-seed", str(DATA_SEED[args.seed]),
        "--manifest-file", str(manifest),
        "--source-config", str(NB068_SOURCE_CONFIG),
        "--brain-model-kwargs", MODEL_KWARGS,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--experiment-id", experiment_id,
        "--design-baseline", "NB-079 Gifford-pretrained wide EEGNet (cell 5); NB-085 for final members",
        "--changed-factor", changed,
        *extra,
    ]
    main()
