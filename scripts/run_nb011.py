"""NB-011: frozen-REVE, five-epoch high-exposure validation gate.

This is deliberately a validation-only screen.  It uses the same seed, batch
size, epoch count, window-hour exposure and persisted validation proxy as
NB-008, so its predeclared gate is a like-for-like short-horizon comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from run_nb002 import _install_windows_resource_shim


# NB-008's persisted epoch-five result, not its earlier erroneous callback
# artifact.  A tie does not justify replacing the established EEGNet path.
GATE_THRESHOLD = 0.5124175549


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Validate launcher arguments without training")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-011" / stamp
    args.output = args.output.resolve()
    if args.check_only:
        print("NB-011 launcher preflight passed; no training started.")
        return
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    print(f"NB-011 artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import yaml
    from lightning.pytorch.callbacks import ModelCheckpoint
    from neuralbench.experiment_config import build_experiment_configs
    from neuralbench.main import Experiment

    # The normal REVE preset returns one configuration per model seed.  Select
    # only seed 33; debug=True would silently change batch size and exposure.
    candidates = build_experiment_configs(
        "eeg", "image", model="reve", dataset="xu2025alljoined",
        downstream_wrapper="linear_probe_mean", retry=True,
    )
    matching = [config for config in candidates if config.get("seed") == 33]
    if len(matching) != 1:
        raise RuntimeError(f"Expected exactly one seed-33 REVE config, got {len(matching)}")
    config = matching[0]
    if config.get("data.batch_size") != 64:
        raise RuntimeError(f"Expected REVE's normal batch size 64, got {config.get('data.batch_size')}")

    config["infra.folder"] = str(args.output / "runs")
    # Normal REVE presets select an automatic local Submitit executor.  On
    # Windows that executor creates a symlink and needs Developer Mode/admin
    # privilege.  Run this one local experiment in the current process instead.
    config["infra.cluster"] = None
    # REVE changes EEG extraction to 200 Hz, which triggers a new cache build.
    # Its nested extractor otherwise inherits the automatic Submitit executor
    # and again spawns a Windows subprocess/symlink.  Keep cache construction
    # in this process as well.  The image-target cache is set likewise so a
    # cold cache cannot reintroduce the same platform-specific failure.
    config["data.neuro.infra.cluster"] = None
    config["data.target.infra.cluster"] = None
    config["seed"] = config["data.seed"] = 33
    config["data.num_workers"] = 0
    config["data.prefetch_factor"] = None
    config["data.persistent_workers"] = False
    config["trainer_config.n_epochs"] = 5
    config["trainer_config.patience"] = 10
    config["trainer_config.enable_progress_bar"] = True
    config["max_neuro_hours_per_epoch"] = 10
    config["validate_before_training"] = False
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}

    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb011-" + digest
    (args.output / "resolved-config.yaml").write_text(
        yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8"
    )
    design = {
        "baseline": "NB-008",
        "purpose": "frozen REVE validation-only gate; no held-out test evaluation",
        "model": "brain-bzh/reve-base, frozen backbone, linear_probe_mean head",
        "primary_metric": "val/batch_inv_norm_rank_mean",
        "gate": {"operator": ">", "threshold": GATE_THRESHOLD, "reference": "NB-008 epoch 5"},
        "matched_controls": {
            "seed": 33, "batch_size": 64, "epochs": 5,
            "max_neuro_hours_per_epoch": 10, "num_workers": 0,
            "validation": "after epoch 3 and final epoch 5",
        },
        "test_phase": "disabled",
    }
    (args.output / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")

    def read_validations() -> list[dict[str, float | int | None]]:
        metrics = list((args.output / "runs").glob("*/curves/version_0/metrics.csv"))
        if len(metrics) != 1:
            raise RuntimeError(f"Expected one persisted metrics.csv, found {len(metrics)}")
        with metrics[0].open(newline="", encoding="utf-8") as handle:
            validations = [
                {
                    # Normal validation logs a zero-based epoch index, whereas
                    # the explicit final validate() call logs the completed
                    # training-epoch count. Keep the label from implying a
                    # non-existent sixth training epoch.
                    "epoch": min(int(row["epoch"]) + 1, 5),
                    "global_step": int(row["step"]),
                    "val_batch_inv_norm_rank_mean": float(row["val/batch_inv_norm_rank_mean"]),
                    "val_loss": None if not row.get("val/loss") else float(row["val/loss"]),
                }
                for row in csv.DictReader(handle)
                if row.get("val/batch_inv_norm_rank_mean")
            ]
        if not validations:
            raise RuntimeError("No persisted validation metrics found; gate decision is unavailable.")
        return validations

    old_setup, old_fit, old_test = Experiment.setup_trainer, Experiment.fit, Experiment._test

    def setup(self, is_test=False, limit_train_batches=None):
        trainer = old_setup(self, is_test=is_test, limit_train_batches=limit_train_batches)
        if not is_test:
            trainer.check_val_every_n_epoch = 3
            for callback in trainer.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.save_weights_only = False
                    callback.save_last = True
        return trainer

    def fit(self, trainer, train_loader, valid_loader):
        result = old_fit(self, trainer, train_loader, valid_loader)
        # Keep the gate evidence identical to NB-008: epoch 3 and epoch 5.
        trainer.validate(model=self._brain_module, dataloaders=[valid_loader], verbose=True)
        return result

    def skip_test(self, loaders, best_model_path):
        return {"test_skipped": True}

    Experiment.setup_trainer, Experiment.fit, Experiment._test = setup, fit, skip_test
    try:
        result = experiment.run()
        validations = read_validations()
        final_metric = validations[-1]["val_batch_inv_norm_rank_mean"]
        decision = "pass" if final_metric > GATE_THRESHOLD else "reject"
        (args.output / "validation-gate.json").write_text(
            json.dumps({"threshold": GATE_THRESHOLD, "validations": validations}, indent=2), encoding="utf-8"
        )
        (args.output / "gate-decision.json").write_text(
            json.dumps({"decision": decision, "threshold": GATE_THRESHOLD,
                        "final_validation_metric": final_metric, "result": result}, indent=2), encoding="utf-8"
        )
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result}, indent=2), encoding="utf-8")
        print(f"NB-011 gate decision: {decision} (final validation={final_metric}, threshold={GATE_THRESHOLD})")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc)}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment.setup_trainer, Experiment.fit, Experiment._test = old_setup, old_fit, old_test


if __name__ == "__main__":
    main()
