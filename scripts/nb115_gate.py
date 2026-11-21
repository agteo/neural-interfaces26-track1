"""NB-115 gate: is training on stim_test trials safe to add to E11? (eval-only, after NB-115V).

Scores, all through the T100b override (``results/NB-115/prep/score-T100b``),
so every model is judged only on the 100 test images NB-115V never trained on:

* NB-115V epoch 30-89 average (``results/LG-NB-115V/<newest>``)
* the NB-079 average (LG-091A), its paired baseline
* E11, and E11+V (``ensemble_predictions.py --per-window``, 12 members)

Predeclared rule (fixed 2026-11-21, before NB-115V was trained), on
``test_held_4rep_T200`` (here a 100-image gallery):

  1. V - NB-079avg invNR difference >= 0, and
  2. (E11+V) - E11 invNR difference >= -0.001.

With 100 images the interval is about +-0.004, so this is a no-harm gate, not
proof of a gain.  PASS means: package E11 + the NB-115F final members.

    python scripts/nb115_gate.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCORE = REPO / "results" / "NB-115" / "prep" / "score-T100b"
E11 = REPO / "results" / "ENS-002" / "E11"
NB079 = REPO / "results" / "LG-091A" / "20261110T134756998511Z"
ENS = REPO / "results" / "ENS-115" / "E11V"
COMPARE = REPO / "results" / "LG-compare" / "HO-NB-115V"
SET = "test_held_4rep_T200"


def run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=REPO, check=True)


def main() -> None:
    found = sorted((REPO / "results" / "LG-NB-115V").glob("2*"))
    if not found:
        raise SystemExit("no results/LG-NB-115V evaluation yet")
    v = found[-1]
    if not ENS.exists():
        members = json.loads((E11 / "ensemble.json").read_text(encoding="utf-8"))["models"]
        run(["scripts/ensemble_predictions.py", "--per-window", "--output", str(ENS),
             *[a for m in members for a in ("--model", m)], "--model", str(v)])
    run(["scripts/lg_heldout.py",
         "--model", f"NB-079avg={NB079}@{SCORE}", "--model", f"V={v}@{SCORE}",
         "--model", f"E11={E11}@{SCORE}", "--model", f"E11V={ENS}@{SCORE}",
         "--pair", "V:NB-079avg", "--pair", "E11V:E11", "--pair", "E11:NB-079avg",
         "--output", str(COMPARE)])
    pairs = json.loads((COMPARE / "heldout.json").read_text(encoding="utf-8"))["pairs"]
    v_diff = pairs["V - NB-079avg"][SET]["inv_norm_rank"]
    e_diff = pairs["E11V - E11"][SET]["inv_norm_rank"]
    ok = v_diff["diff"] >= 0 and e_diff["diff"] >= -0.001
    verdict = {"verdict": "PASS" if ok else "FAIL",
               "rule": "T100b T200 invNR: V - NB-079avg >= 0 and (E11+V) - E11 >= -0.001",
               "V_minus_NB079avg": v_diff, "E11V_minus_E11": e_diff,
               "E11_minus_NB079avg": pairs["E11 - NB-079avg"][SET]["inv_norm_rank"],
               "V_minus_NB079avg_top5": pairs["V - NB-079avg"][SET]["top5"],
               "V_minus_NB079avg_full_invNR": pairs["V - NB-079avg"]["test_held_4rep"]["inv_norm_rank"],
               "V_eval": str(v)}
    (COMPARE / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    print(verdict["verdict"])


if __name__ == "__main__":
    main()
