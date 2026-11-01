"""NB-060: read-only calibration of NB-058's self-distillation loss scale."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


NB058_ROOT = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-058\20261029T161730048937Z")
TARGET_FRACTION = 0.02
WEIGHTS = (100.0, 500.0, 1000.0, 2000.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=NB058_ROOT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    provenance = json.loads((source / "selected-checkpoint-provenance.json").read_text())
    events = [json.loads(line) for line in (source / "events.jsonl").read_text().splitlines()]
    selected = provenance["matching_validation_event"]
    matching = [e for e in events if e.get("event") == "validation" and e.get("step") == selected["step"]]
    if len(matching) != 1:
        raise RuntimeError("Expected exactly one selected validation event")
    metrics = matching[0]["metrics"]
    retrieval = float(metrics["train/loss_epoch"])
    kl = float(metrics["train/distillation_loss_epoch"])
    if not retrieval > 0 or not kl > 0:
        raise RuntimeError("Selected-event loss terms must be positive")
    recommended = TARGET_FRACTION * retrieval / kl
    report = {
        "mode": "read-only calibration; no model, optimizer, or data-loader update",
        "source_checkpoint": provenance["selected_copy"],
        "source_checkpoint_sha256": provenance["selected_sha256"],
        "selected_epoch": selected["epoch"], "selected_step": selected["step"],
        "retrieval_loss_epoch": retrieval, "raw_distillation_loss_epoch": kl,
        "candidate_weights": [{"weight": w, "weighted_kl": w * kl, "fraction_of_retrieval": w * kl / retrieval} for w in WEIGHTS],
        "target_fraction": TARGET_FRACTION,
        "recommended_weight_unrounded": recommended,
        "recommended_weight": 1000.0,
        "decision_rule": "Use 1000.0 for one paired full run: it is the nearest predeclared candidate to a 2% teacher-loss contribution. Do not tune further on this split.",
    }
    print(json.dumps(report, indent=2))
    if args.check_only:
        print("NB-060 preflight passed; no artifact written.")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(__file__).resolve().parents[2] / "results" / "NB-060" / stamp
    output.mkdir(parents=True)
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "status.json").write_text(json.dumps({"status": "completed", "result": report}, indent=2) + "\n")
    print(f"NB-060 artifact: {output}")


if __name__ == "__main__":
    main()
