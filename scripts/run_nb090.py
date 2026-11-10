"""NB-090: within-participant ceiling diagnostic (never an upload candidate).

The NB-079 recipe, unchanged, on the ``prepare_nb090.py`` split: the two
validation participants also train on half ("half A") of the training images.
Evaluate its epoch 30-89 average on the other images only (``lg_compare.py
--query-images results/NB-090/prep/query-images.json``) against the NB-079
average on the same queries.  The launcher refuses prep files whose hashes
differ from the prep audit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from run_nb088 import launch

REPO = Path(__file__).resolve().parents[1]
PREP = REPO / "results" / "NB-090" / "prep"


if __name__ == "__main__":
    audit = json.loads((PREP / "audit.json").read_text(encoding="utf-8"))
    manifest = PREP / "ceiling-manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != audit["manifest_sha256"]:
        raise SystemExit("ceiling-manifest.json does not match the prep audit; rerun scripts/prepare_nb090.py")
    launch(
        "NB-090", [],
        "diagnostic: validation participants /13 and /20 also train on half A of the training images",
        split=["--manifest-file", str(manifest)],
    )
