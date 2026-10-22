#!/usr/bin/env python3
"""Create and validate Track 1 experiment records.

This tool deliberately validates structure and ledger consistency. It does not
infer scientific conclusions or overwrite experiment results.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
LEDGER = EXPERIMENTS / "ledger.csv"
TEMPLATE = EXPERIMENTS / "templates" / "experiment.md"
CONFIGS = EXPERIMENTS / "configs"

REQUIRED_SECTIONS = (
    "Decision question",
    "Hypothesis",
    "One change from baseline",
    "Fixed setup",
    "Launch plan",
    "Results",
    "Decision",
    "Reproducibility and artifacts",
    "Notes",
)
LEDGER_FIELDS = (
    "experiment_id",
    "date_utc",
    "phase",
    "objective",
    "dataset",
    "model",
    "training_mode",
    "seed",
    "split",
    "run_status",
    "primary_metric_name",
    "primary_metric",
    "secondary_metric_name",
    "secondary_metric",
    "checkpoint_ref",
    "config_ref",
    "code_commit",
    "neuralbench_version",
    "hardware",
    "training_time_s",
    "notes",
)
EXPERIMENT_ID = re.compile(r"^NB-\d{3}$")


def load_ledger() -> list[dict[str, str]]:
    with LEDGER.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != LEDGER_FIELDS:
            raise ValueError("ledger.csv columns do not match the expected schema")
        return list(reader)


def experiment_id_from_path(path: Path) -> str:
    experiment_id = path.stem
    if not EXPERIMENT_ID.fullmatch(experiment_id):
        raise ValueError("experiment filename must look like NB-001.md")
    return experiment_id


def is_missing(value: str | None) -> bool:
    return not value or value.strip().lower() in {"—", "-", "pending", "unknown", "head"}


def validate(path: Path) -> int:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        experiment_id = experiment_id_from_path(path)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    if not path.is_file():
        print(f"ERROR: missing experiment document: {path}")
        return 1

    text = path.read_text(encoding="utf-8")
    if not text.startswith(f"# {experiment_id} —"):
        errors.append(f"first heading must start with '# {experiment_id} —'")
    status_match = re.search(r"^Status:\s*(planned|running|completed|rejected)\s*$", text, re.MULTILINE)
    if not status_match:
        errors.append("missing valid Status line")
        status = None
    else:
        status = status_match.group(1)
    for section in REQUIRED_SECTIONS:
        if f"## {section}" not in text:
            errors.append(f"missing section: {section}")

    try:
        rows = load_ledger()
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        rows = []
    matching = [row for row in rows if row["experiment_id"] == experiment_id]
    if len(matching) != 1:
        errors.append(f"ledger must contain exactly one row for {experiment_id}; found {len(matching)}")
    elif status is not None:
        row = matching[0]
        if row["run_status"] != status:
            errors.append(
                f"status mismatch: document={status}, ledger={row['run_status']}"
            )
        expected_config = f"experiments/configs/{path.name}"
        if row["config_ref"] != expected_config:
            warnings.append(f"config_ref is '{row['config_ref']}', expected '{expected_config}'")
        if status == "completed":
            for field in (
                "dataset",
                "model",
                "seed",
                "primary_metric_name",
                "primary_metric",
                "checkpoint_ref",
                "config_ref",
                "code_commit",
                "hardware",
                "training_time_s",
            ):
                if is_missing(row[field]):
                    errors.append(f"completed run is missing ledger field: {field}")
        elif status == "planned" and not is_missing(row["primary_metric"]):
            warnings.append("planned run already has a primary metric")

    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(f"VALID: {experiment_id} ({status})")
    return 0


def create(args: argparse.Namespace) -> int:
    if not EXPERIMENT_ID.fullmatch(args.experiment_id):
        print("ERROR: experiment ID must look like NB-003")
        return 1
    destination = CONFIGS / f"{args.experiment_id}.md"
    if destination.exists():
        print(f"ERROR: experiment document already exists: {destination}")
        return 1
    rows = load_ledger()
    if any(row["experiment_id"] == args.experiment_id for row in rows):
        print(f"ERROR: ledger already contains {args.experiment_id}")
        return 1
    if args.baseline != "none" and not any(row["experiment_id"] == args.baseline for row in rows):
        print(f"ERROR: baseline is not in ledger: {args.baseline}")
        return 1

    template = TEMPLATE.read_text(encoding="utf-8")
    document = template.replace("EXPERIMENT-ID", args.experiment_id)
    document = document.replace("short descriptive title", args.title)
    document = document.replace("`NB-XXX` or `none`", f"`{args.baseline}`")
    document = document.replace(
        "Status: planned | running | completed | rejected", "Status: planned"
    )
    destination.write_text(document, encoding="utf-8")

    row = {field: "pending" for field in LEDGER_FIELDS}
    row.update(
        {
            "experiment_id": args.experiment_id,
            "date_utc": datetime.now(timezone.utc).date().isoformat(),
            "phase": "planned",
            "objective": "eeg-to-image",
            "run_status": "planned",
            "config_ref": f"experiments/configs/{destination.name}",
            "code_commit": "HEAD",
            "neuralbench_version": "0.4.0",
            "notes": f"Created from experiment template; baseline={args.baseline}",
        }
    )
    with LEDGER.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS)
        writer.writerow(row)
    print(f"Created {destination.relative_to(ROOT)} and a planned ledger row.")
    return 0


def list_experiments(_: argparse.Namespace) -> int:
    for row in load_ledger():
        print(f"{row['experiment_id']:8} {row['run_status']:10} {row['dataset']:20} {row['model']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("validate", help="validate one experiment document and ledger row")
    check.add_argument("document", type=Path)
    check.set_defaults(func=lambda args: validate(args.document))

    new = commands.add_parser("new", help="create a planned experiment document and ledger row")
    new.add_argument("experiment_id")
    new.add_argument("title")
    new.add_argument("--baseline", default="none")
    new.set_defaults(func=create)

    listing = commands.add_parser("list", help="list experiment IDs and statuses")
    listing.set_defaults(func=list_experiments)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
