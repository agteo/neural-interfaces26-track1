"""NB-069: third-split seed-34 calibrated frozen-teacher distillation."""

from __future__ import annotations

import sys
from pathlib import Path

from run_nb017 import main


NB053_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-053\20261029T053539967593Z\split-manifest.json")
NB051_MANIFEST = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-051\20261029T041248795431Z\split-manifest.json")


def _take(name: str, description: str) -> str:
    if name not in sys.argv:
        raise SystemExit(f"NB-069 requires {name} <{description}>")
    index = sys.argv.index(name)
    if index + 1 >= len(sys.argv):
        raise SystemExit(f"NB-069 requires a value after {name}")
    value = sys.argv[index + 1]
    del sys.argv[index:index + 2]
    return value


if __name__ == "__main__":
    manifest = _take("--manifest", "NB067-split-manifest.json")
    teacher = _take("--teacher-checkpoint", "NB067-selected.ckpt")
    sys.argv = [
        sys.argv[0], "--epochs", "30", "--model-seed", "34", "--data-seed", "33", "--split-seed", "35",
        "--exclude-validation-manifest", str(NB053_MANIFEST),
        "--exclude-validation-manifest", str(NB051_MANIFEST),
        "--manifest-reference", manifest,
        "--pre-stimulus-mask-samples", "24", "--per-window-channel-normalize",
        "--distill-teacher-checkpoint", teacher, "--distill-weight", "1000", "--distill-temperature", "0.07",
        "--experiment-id", "NB-069",
        "--design-baseline", "NB-068 third-split seed-34 normalized/masked no-teacher control",
        "--changed-factor", "add frozen NB-067 teacher batch-target KL self-distillation at fixed weight1000 and temperature0.07",
        *sys.argv[1:],
    ]
    main()
