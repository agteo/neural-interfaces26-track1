"""NB-010: in-process frozen-REVE readiness smoke test; not a score run."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from run_nb002 import _install_windows_resource_shim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Validate launcher arguments without training")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-010" / stamp
    args.output = args.output.resolve()
    if args.check_only:
        print("NB-010 launcher preflight passed; no training started.")
        return
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    print(f"NB-010 artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import yaml
    from neuralbench.experiment_config import build_experiment_configs
    from neuralbench.main import Experiment

    configs = build_experiment_configs(
        "eeg", "image", model="reve", dataset="xu2025alljoined",
        downstream_wrapper="linear_probe_mean", debug=True, retry=True,
    )
    if len(configs) != 1:
        raise RuntimeError(f"Expected one debug REVE configuration, got {len(configs)}")
    config = configs[0]
    config["infra.folder"] = str(args.output / "runs")
    config["seed"] = config["data.seed"] = 33
    config["data.num_workers"] = 0
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}

    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb010-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    (args.output / "resolved-config.yaml").write_text(yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8")
    (args.output / "design.json").write_text(json.dumps({
        "model": "REVE base (brain-bzh/reve-base)", "adaptation": "linear_probe_mean",
        "backbone": "frozen", "dataset": "Xu2025Alljoined", "seed": 33,
        "debug": {"epochs": 2, "train_batches_per_epoch": 5, "val_batches_per_epoch": 5},
        "test_phase": "disabled", "purpose": "download/cache/GPU-memory/readiness only",
    }, indent=2), encoding="utf-8")

    old_test = Experiment._test

    def skip_test(self, loaders, best_model_path):
        return {"test_skipped": True}

    Experiment._test = skip_test
    try:
        result = experiment.run()
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result}, indent=2), encoding="utf-8")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc)}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment._test = old_test


if __name__ == "__main__":
    main()
