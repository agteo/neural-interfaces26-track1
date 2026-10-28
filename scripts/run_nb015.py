"""NB-015: full high-exposure EEGNet replication with model seed 35."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from run_nb002 import _install_windows_resource_shim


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


def _load_resume(path: Path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    required = {"epoch", "global_step", "state_dict", "optimizer_states", "lr_schedulers", "loops", "callbacks"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"Not a full resumable Lightning checkpoint; missing: {sorted(missing)}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh artifact directory (or the original one when resuming)")
    parser.add_argument("--resume", type=Path, help="Full Lightning checkpoint to continue in its original artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Validate launcher arguments without training")
    parser.add_argument("--experiment-id", default="NB-015", help="Artifact identifier used by a thin experiment wrapper")
    parser.add_argument("--source-config", type=Path,
                        help="Read-only NeuralBench run-time config to use as the starting point")
    parser.add_argument("--model-seed", type=int, default=35)
    parser.add_argument("--data-seed", type=int, default=33)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--max-neuro-hours-per-epoch", type=float, default=10)
    parser.add_argument("--expected-source-name",
                        help="Fail preflight unless the source config names this dataset")
    args = parser.parse_args()
    if args.epochs < 1 or args.max_neuro_hours_per_epoch <= 0:
        raise ValueError("--epochs and --max-neuro-hours-per-epoch must be positive")
    repo = Path(__file__).resolve().parents[1]
    resume_checkpoint = args.resume.resolve() if args.resume else None
    if resume_checkpoint is not None and not resume_checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_checkpoint}")
    if resume_checkpoint is not None:
        original_output = resume_checkpoint.parents[2]
        if args.output is None:
            args.output = original_output
        elif args.output.resolve() != original_output:
            raise ValueError("A resume must use the checkpoint's original artifact directory")
    elif args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results" / args.experiment_id / stamp
    args.output = args.output.resolve()
    default_source = next((repo.parent / "results/neuralbench.main.Experiment.run,1").glob("*be64beec"))
    source_config = (args.source_config.resolve() if args.source_config else default_source / "config.yaml")
    if not source_config.is_file():
        raise FileNotFoundError(f"Source NeuralBench config does not exist: {source_config}")
    import yaml
    source_config_data = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    study = source_config_data.get("data", {}).get("study", {})
    source_name = (
        study.get("source", {}).get("name")
        or study.get("steps", {}).get("source", {}).get("name")
    )
    if args.expected_source_name and source_name != args.expected_source_name:
        raise ValueError(
            f"Source dataset mismatch: expected {args.expected_source_name!r}, found {source_name!r}"
        )
    if args.check_only:
        if resume_checkpoint is not None:
            state = _load_resume(resume_checkpoint)
            print(f"Resume checkpoint valid: epoch {state['epoch']}, step {state['global_step']}.")
        print(json.dumps({
            "source_config": str(source_config), "source_dataset": source_name,
            "model_seed": args.model_seed, "data_seed": args.data_seed,
            "epochs": args.epochs, "max_neuro_hours_per_epoch": args.max_neuro_hours_per_epoch,
        }, indent=2))
        print(f"{args.experiment_id} launcher preflight passed; no training started.")
        return
    if args.output.exists() and resume_checkpoint is None:
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=resume_checkpoint is not None)
    log = (args.output / "training.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = TeeStream(sys.stdout, log), TeeStream(sys.stderr, log)
    print(f"{args.experiment_id} artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import torch
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from neuralbench.main import Experiment

    config = source_config_data
    config["infra"]["folder"] = str(args.output / "runs")
    config["infra"]["mode"] = "retry"
    config["infra"]["cluster"] = None
    # Keep the image split fixed while changing only the model/training seed.
    config["seed"] = args.model_seed
    config["data"]["seed"] = args.data_seed
    config["data"]["num_workers"] = 0
    config["data"]["prefetch_factor"] = None
    config["data"]["persistent_workers"] = False
    config["trainer_config"]["n_epochs"] = args.epochs
    config["trainer_config"]["patience"] = 5
    config["trainer_config"]["enable_progress_bar"] = True
    config["max_neuro_hours_per_epoch"] = args.max_neuro_hours_per_epoch
    config["validate_before_training"] = True
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}

    resume_state = _load_resume(resume_checkpoint) if resume_checkpoint else None
    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}" + args.experiment_id.lower() + "-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    (args.output / "resolved-config.yaml").write_text(
        yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8"
    )
    (args.output / "design.json").write_text(json.dumps({
        "source_config": str(source_config), "source_config_sha256": hashlib.sha256(source_config.read_bytes()).hexdigest(),
        "training": {"epochs": args.epochs, "max_neuro_hours_per_epoch": args.max_neuro_hours_per_epoch},
        "seeds": {"model": args.model_seed, "data": args.data_seed},
        "data_num_workers": 0, "validation": "full set every epoch",
        "selection": "maximize val/batch_inv_norm_rank_mean", "test": "once after training only",
    }, indent=2), encoding="utf-8")
    if resume_state is not None:
        (args.output / "resume.json").write_text(json.dumps({
            "checkpoint": str(resume_checkpoint), "artifact_directory": str(args.output),
            "sha256": hashlib.sha256(resume_checkpoint.read_bytes()).hexdigest(),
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

    old_setup, old_fit = Experiment.setup_trainer, Experiment.fit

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
        if self.validate_before_training and resume_checkpoint is None:
            trainer.validate(model=self._brain_module, dataloaders=[valid_loader])
        return trainer.fit(model=self._brain_module, train_dataloaders=train_loader,
                           val_dataloaders=valid_loader,
                           ckpt_path=None if resume_checkpoint is None else str(resume_checkpoint))

    Experiment.setup_trainer, Experiment.fit = setup, fit
    try:
        result = experiment.run()
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        checksums = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.output.rglob("*.ckpt")}
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result,
            "checkpoints": checksums}, indent=2), encoding="utf-8")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc)}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment.setup_trainer, Experiment.fit = old_setup, old_fit


if __name__ == "__main__":
    main()


