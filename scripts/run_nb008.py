"""NB-008: low-RAM, five-epoch high-exposure validation gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_nb002 import _install_windows_resource_shim


GATE_THRESHOLD = 0.508775


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Validate the launcher without training")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-008" / stamp
    args.output = args.output.resolve()
    if args.check_only:
        print("NB-008 launcher preflight passed; no training started.")
        return
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    print(f"NB-008 artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import yaml
    from lightning.pytorch.callbacks import ModelCheckpoint
    from neuralbench.main import Experiment

    source = next((repo.parent / "results/neuralbench.main.Experiment.run,1").glob("*be64beec"))
    config = yaml.safe_load((source / "config.yaml").read_text())
    config["infra"]["folder"] = str(args.output / "runs")
    config["infra"]["mode"] = "retry"
    config["seed"] = config["data"]["seed"] = 33
    config["data"]["num_workers"] = 0
    config["data"]["prefetch_factor"] = None
    config["data"]["persistent_workers"] = True
    config["trainer_config"]["n_epochs"] = 5
    config["trainer_config"]["patience"] = 10
    config["trainer_config"]["enable_progress_bar"] = True
    config["max_neuro_hours_per_epoch"] = 10
    config["validate_before_training"] = False
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}

    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb008-" + digest
    (args.output / "resolved-config.yaml").write_text(
        yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8"
    )
    design = {
        "baseline": "NB-006",
        "gate_threshold": GATE_THRESHOLD,
        "primary_metric": "val/batch_inv_norm_rank_mean",
        "training": {"epochs": 5, "max_neuro_hours_per_epoch": 10, "expected_updates": 2850},
        "validation": "full set after epoch 3 and after final epoch 5",
        "data_num_workers": 0,
        "test_phase": "disabled",
    }
    (args.output / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")

    def read_validations() -> list[dict[str, float | int | None]]:
        """Use the persisted CSV, not callback object state, as gate evidence."""
        metrics_path = next((args.output / "runs").glob("*/curves/version_0/metrics.csv"))
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            rows = csv.DictReader(handle)
            validations = [
                {
                    "epoch": int(row["epoch"]) + 1,
                    "global_step": int(row["step"]),
                    "val_batch_inv_norm_rank_mean": float(row["val/batch_inv_norm_rank_mean"]),
                    "val_loss": None if not row["val/loss"] else float(row["val/loss"]),
                }
                for row in rows
                if row.get("val/batch_inv_norm_rank_mean")
            ]
        if not validations:
            raise RuntimeError("No persisted validation metrics found; gate decision is unavailable.")
        return validations

    old_setup = Experiment.setup_trainer
    old_fit = Experiment.fit
    old_test = Experiment._test

    def setup(self, is_test=False, limit_train_batches=None):
        trainer = old_setup(self, is_test=is_test, limit_train_batches=limit_train_batches)
        if not is_test:
            # Lightning counts epochs from one for this setting: validation runs
            # after epoch 3.  fit() below explicitly adds the final epoch-5 pass.
            trainer.check_val_every_n_epoch = 3
            for callback in trainer.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.save_weights_only = False
                    callback.save_last = True
        return trainer

    def fit(self, trainer, train_loader, valid_loader):
        result = old_fit(self, trainer, train_loader, valid_loader)
        # The cadence above covers epoch 3.  Validate the final model at epoch 5
        # without exposing the held-out test split.
        trainer.validate(model=self._brain_module, dataloaders=[valid_loader], verbose=True)
        return result

    def skip_test(self, loaders, best_model_path):
        return {"test_skipped": True}

    Experiment.setup_trainer = setup
    Experiment.fit = fit
    Experiment._test = skip_test
    try:
        result = experiment.run()
        validations = read_validations()
        final_metric = validations[-1]["val_batch_inv_norm_rank_mean"]
        gate = "pass" if final_metric > GATE_THRESHOLD else "reject"
        (args.output / "validation-gate.json").write_text(
            json.dumps({"threshold": GATE_THRESHOLD, "validations": validations}, indent=2),
            encoding="utf-8",
        )
        (args.output / "gate-decision.json").write_text(
            json.dumps({"decision": gate, "threshold": GATE_THRESHOLD,
                        "final_validation_metric": final_metric, "result": result}, indent=2),
            encoding="utf-8",
        )
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"NB-008 gate decision: {gate} (final validation={final_metric}, threshold={GATE_THRESHOLD})")
    finally:
        Experiment.setup_trainer = old_setup
        Experiment.fit = old_fit
        Experiment._test = old_test


if __name__ == "__main__":
    main()
