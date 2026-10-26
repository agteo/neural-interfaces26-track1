"""NB-012: full frozen-REVE confirmation at NB-009's exposure budget."""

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
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    parser.add_argument("--resume", type=Path, help="Full Lightning checkpoint to continue in a fresh artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Validate launcher arguments without training")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    resume_checkpoint = args.resume.resolve() if args.resume else None
    if resume_checkpoint is not None and not resume_checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_checkpoint}")
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-012" / stamp
    args.output = args.output.resolve()
    if args.check_only:
        if resume_checkpoint is not None:
            state = _load_resume(resume_checkpoint)
            print(f"Resume checkpoint valid: epoch {state['epoch']}, step {state['global_step']}.")
        print("NB-012 launcher preflight passed; no training started.")
        return
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    log = (args.output / "training.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = TeeStream(sys.stdout, log), TeeStream(sys.stderr, log)
    print(f"NB-012 artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import torch
    import yaml
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from neuralbench.experiment_config import build_experiment_configs
    from neuralbench.main import Experiment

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
    # Avoid Windows Submitit symlink/subprocess failures both for the run and
    # for REVE's new 200 Hz preprocessing cache.
    config["infra.cluster"] = None
    config["data.neuro.infra.cluster"] = None
    config["data.target.infra.cluster"] = None
    config["seed"] = config["data.seed"] = 33
    config["data.num_workers"] = 0
    config["data.prefetch_factor"] = None
    config["data.persistent_workers"] = False
    config["trainer_config.n_epochs"] = 40
    config["trainer_config.patience"] = 5
    config["trainer_config.enable_progress_bar"] = True
    config["max_neuro_hours_per_epoch"] = 10
    config["validate_before_training"] = True
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}

    resume_state = _load_resume(resume_checkpoint) if resume_checkpoint else None
    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb012-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    (args.output / "resolved-config.yaml").write_text(
        yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8"
    )
    (args.output / "design.json").write_text(json.dumps({
        "baseline": "NB-009", "gate": "NB-011 passed at 0.513080894947052",
        "model": "brain-bzh/reve-base frozen backbone + linear_probe_mean",
        "training": {"epochs": 40, "max_neuro_hours_per_epoch": 10, "expected_updates": 22520},
        "data_num_workers": 0, "validation": "full set every epoch",
        "selection": "maximize val/batch_inv_norm_rank_mean", "test": "once after training only",
    }, indent=2), encoding="utf-8")
    if resume_state is not None:
        (args.output / "resume.json").write_text(json.dumps({
            "checkpoint": str(resume_checkpoint),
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
