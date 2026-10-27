"""NB-014: validation-only fresh low-learning-rate EEGNet continuation gate.

This imports NB-013's selected model weights, but deliberately does not resume
its optimizer, scheduler, trainer progress, or callbacks. It is therefore a
new short experiment, not an extension of NB-013's completed OneCycle run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from run_nb002 import _install_windows_resource_shim


SOURCE_CHECKPOINT_RELATIVE = Path(
    "results/NB-013/20261026T130824535926Z/runs/"
    "nb013-7e562a7987b2b58b780f/best.ckpt"
)
SOURCE_SHA256 = "b525bbff60b3bf4e526a831285c878c61083898981851a9500722c776033da6d"
BASELINE_VALIDATION_RANK = 0.5808724761
IMPROVEMENT_MARGIN = 0.001
GATE_THRESHOLD = BASELINE_VALIDATION_RANK + IMPROVEMENT_MARGIN


class TeeStream:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def _load_full_resume(path: Path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    required = {"epoch", "global_step", "state_dict", "optimizer_states", "lr_schedulers", "loops", "callbacks"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"Not a full resumable Lightning checkpoint; missing: {sorted(missing)}")
    return state


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    parser.add_argument("--resume", type=Path, help="An interrupted NB-014 full checkpoint to resume")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without training")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    source_checkpoint = (repo.parent / SOURCE_CHECKPOINT_RELATIVE).resolve()
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"NB-013 source checkpoint does not exist: {source_checkpoint}")
    source_sha = _sha256(source_checkpoint)
    if source_sha.lower() != SOURCE_SHA256:
        raise ValueError(f"NB-013 source checksum mismatch: expected {SOURCE_SHA256}, got {source_sha}")
    resume_checkpoint = args.resume.resolve() if args.resume else None
    if resume_checkpoint is not None and not resume_checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_checkpoint}")
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-014" / stamp
    args.output = args.output.resolve()
    if args.check_only:
        if resume_checkpoint is not None:
            state = _load_full_resume(resume_checkpoint)
            print(f"NB-014 resume checkpoint valid: epoch {state['epoch']}, step {state['global_step']}.")
        print(f"NB-014 source checkpoint verified: {source_checkpoint}")
        print("NB-014 launcher preflight passed; no training started.")
        return
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    log = (args.output / "training.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = TeeStream(sys.stdout, log), TeeStream(sys.stderr, log)
    print(f"NB-014 artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import yaml
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from neuralbench.main import Experiment

    config_source = next((repo.parent / "results/neuralbench.main.Experiment.run,1").glob("*be64beec/config.yaml"), None)
    if config_source is None:
        raise FileNotFoundError("Could not locate the retained NB-002 EEGNet base configuration.")
    config = yaml.safe_load(config_source.read_text(encoding="utf-8"))
    config["infra"]["folder"] = str(args.output / "runs")
    config["infra"]["mode"] = "retry"
    config["infra"]["cluster"] = None
    config["seed"] = 34
    config["data"]["seed"] = 33
    config["data"]["num_workers"] = 0
    config["data"]["prefetch_factor"] = None
    config["data"]["persistent_workers"] = False
    config["trainer_config"]["n_epochs"] = 5
    config["trainer_config"]["patience"] = 10
    config["trainer_config"]["enable_progress_bar"] = True
    config["max_neuro_hours_per_epoch"] = 10
    config["validate_before_training"] = False
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}
    # Model weights only. Lightning creates a fresh AdamW optimizer and schedule.
    config["pretrained_weights_fname"] = str(source_checkpoint)
    config["lightning_optimizer_config"]["optimizer"]["lr"] = 1e-5
    config["lightning_optimizer_config"]["scheduler"]["kwargs"]["max_lr"] = 1e-5

    resume_state = _load_full_resume(resume_checkpoint) if resume_checkpoint else None
    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb014-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    (args.output / "resolved-config.yaml").write_text(yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8")
    (args.output / "design.json").write_text(json.dumps({
        "baseline": "NB-013", "source_checkpoint": str(source_checkpoint), "source_sha256": source_sha,
        "weight_transfer": "model weights only; optimizer/scheduler/trainer state reset",
        "training": {"epochs": 5, "max_neuro_hours_per_epoch": 10, "expected_new_updates": 2815},
        "optimizer": {"name": "AdamW", "fresh_peak_learning_rate": 1e-5},
        "validation": "full set before training and after every epoch", "test_phase": "disabled",
        "gate": {"operator": ">", "baseline": BASELINE_VALIDATION_RANK,
                 "margin": IMPROVEMENT_MARGIN, "threshold": GATE_THRESHOLD},
    }, indent=2), encoding="utf-8")
    if resume_state is not None:
        (args.output / "resume.json").write_text(json.dumps({
            "checkpoint": str(resume_checkpoint), "sha256": _sha256(resume_checkpoint),
            "epoch": resume_state["epoch"], "global_step": resume_state["global_step"],
        }, indent=2), encoding="utf-8")

    def event(name: str, **data) -> None:
        with (args.output / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": name, "utc": datetime.now(timezone.utc).isoformat(), **data}) + "\n")

    class Audit(Callback):
        def on_train_epoch_start(self, trainer, module):
            self.started = time.perf_counter()

        def on_train_epoch_end(self, trainer, module):
            event("epoch", epoch=trainer.current_epoch, step=trainer.global_step,
                  elapsed_s=time.perf_counter() - self.started,
                  lr=trainer.optimizers[0].param_groups[0]["lr"])

        def on_validation_epoch_end(self, trainer, module):
            metrics = {key: float(value.item()) for key, value in trainer.callback_metrics.items() if value.numel() == 1}
            event("validation", epoch=trainer.current_epoch, step=trainer.global_step, metrics=metrics)

    def read_post_training_validations() -> list[dict[str, float | int]]:
        metric_files = list((args.output / "runs").glob("*/curves/version_0/metrics.csv"))
        if len(metric_files) != 1:
            raise RuntimeError(f"Expected one persisted metrics.csv, found {len(metric_files)}")
        with metric_files[0].open(newline="", encoding="utf-8") as handle:
            rows = [
                {"epoch": int(row["epoch"]), "step": int(row["step"]),
                 "val_batch_inv_norm_rank_mean": float(row["val/batch_inv_norm_rank_mean"])}
                for row in csv.DictReader(handle)
                if row.get("val/batch_inv_norm_rank_mean") and int(row["step"]) > 0
            ]
        if not rows:
            raise RuntimeError("No persisted post-training validation metrics found; gate decision is unavailable.")
        return rows

    old_setup, old_fit, old_test = Experiment.setup_trainer, Experiment.fit, Experiment._test

    def setup(self, is_test=False, limit_train_batches=None):
        trainer = old_setup(self, is_test=is_test, limit_train_batches=limit_train_batches)
        if not is_test:
            for callback in trainer.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.save_weights_only = False
                    callback.save_last = True
            trainer.callbacks.insert(0, Audit())
        return trainer

    def fit(self, trainer, train_loader, valid_loader):
        if resume_checkpoint is None:
            baseline = trainer.validate(model=self._brain_module, dataloaders=[valid_loader])
            (args.output / "baseline-validation.json").write_text(json.dumps({
                "source": "NB-013 selected model weights before NB-014 training", "metrics": baseline,
            }, indent=2), encoding="utf-8")
        return trainer.fit(model=self._brain_module, train_dataloaders=train_loader,
                           val_dataloaders=valid_loader,
                           ckpt_path=None if resume_checkpoint is None else str(resume_checkpoint))

    def skip_test(self, loaders, best_model_path):
        return {"test_skipped": True}

    Experiment.setup_trainer, Experiment.fit, Experiment._test = setup, fit, skip_test
    try:
        result = experiment.run()
        validations = read_post_training_validations()
        best = max(validations, key=lambda row: row["val_batch_inv_norm_rank_mean"])
        decision = "pass" if best["val_batch_inv_norm_rank_mean"] > GATE_THRESHOLD else "reject"
        gate = {"decision": decision, "baseline": BASELINE_VALIDATION_RANK,
                "margin": IMPROVEMENT_MARGIN, "threshold": GATE_THRESHOLD,
                "post_training_validations": validations, "best_post_training": best}
        (args.output / "gate-decision.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        checksums = {str(path): _sha256(path) for path in args.output.rglob("*.ckpt")}
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result,
            "gate": gate, "checkpoints": checksums}, indent=2), encoding="utf-8")
        print(f"NB-014 gate decision: {decision} (best validation={best['val_batch_inv_norm_rank_mean']}, threshold={GATE_THRESHOLD})")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc)}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment.setup_trainer, Experiment.fit, Experiment._test = old_setup, old_fit, old_test


if __name__ == "__main__":
    main()
