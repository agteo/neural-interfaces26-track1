"""NB-016: selective final-block REVE fine-tuning validation gate.

Only REVE transformer block 21 (the last of 22 blocks) and the new retrieval
head are trainable. All earlier pretrained layers remain frozen.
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


FROZEN_REVE_GATE = 0.5130808950
IMPROVEMENT_MARGIN = 0.003
GATE_THRESHOLD = FROZEN_REVE_GATE + IMPROVEMENT_MARGIN
HEAD_MAX_LR = 5e-4
BACKBONE_MAX_LR = 2e-5
BACKBONE_WEIGHT_DECAY = 0.01
LAST_BLOCK = "transformer.layers.21"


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
    parser.add_argument("--resume", type=Path, help="Full interrupted NB-016 checkpoint to continue")
    parser.add_argument("--check-only", action="store_true", help="Validate arguments without training")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    resume_checkpoint = args.resume.resolve() if args.resume else None
    if resume_checkpoint is not None and not resume_checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_checkpoint}")
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-016" / stamp
    args.output = args.output.resolve()
    if args.check_only:
        if resume_checkpoint is not None:
            state = _load_full_resume(resume_checkpoint)
            print(f"NB-016 resume checkpoint valid: epoch {state['epoch']}, step {state['global_step']}.")
        print("NB-016 launcher preflight passed; no training started.")
        return
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    log = (args.output / "training.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = TeeStream(sys.stdout, log), TeeStream(sys.stderr, log)
    print(f"NB-016 artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import torch
    import yaml
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from neuralbench.experiment_config import build_experiment_configs
    from neuralbench.main import Experiment
    from neuralbench.pl_module import BrainModule

    candidates = build_experiment_configs(
        "eeg", "image", model="reve", dataset="xu2025alljoined",
        downstream_wrapper="linear_probe_mean", retry=True,
    )
    matching = [config for config in candidates if config.get("seed") == 33]
    if len(matching) != 1:
        raise RuntimeError(f"Expected exactly one seed-33 REVE config, got {len(matching)}")
    config = matching[0]
    if config.get("data.batch_size") != 64:
        raise RuntimeError(f"Expected normal REVE batch size 64, got {config.get('data.batch_size')}")

    config["infra.folder"] = str(args.output / "runs")
    config["infra.cluster"] = None
    # Preserve NB-011's Windows-safe in-process cache behavior for the REVE
    # 200 Hz extractor and image-target cache.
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
    # Freeze all pretrained REVE parameters except the final transformer block.
    # strict_matching=False makes this a dotted-name pattern, not a top-level
    # module-name match. The wrapper's new retrieval probe stays trainable.
    config["downstream_model_wrapper.layers_to_unfreeze"] = [LAST_BLOCK]
    config["downstream_model_wrapper.strict_matching"] = False
    config["downstream_model_wrapper.unfreeze_at_epoch"] = None

    resume_state = _load_full_resume(resume_checkpoint) if resume_checkpoint else None
    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb016-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    (args.output / "resolved-config.yaml").write_text(
        yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8"
    )
    policy = {
        "head": {"max_lr": HEAD_MAX_LR, "weight_decay": 0.0},
        "final_reve_block": {"pattern": LAST_BLOCK, "max_lr": BACKBONE_MAX_LR,
                             "weight_decay": BACKBONE_WEIGHT_DECAY},
        "frozen_backbone": "all other REVE parameters",
        "scheduler": {"name": "OneCycleLR", "pct_start": 0.1, "anneal_strategy": "cos"},
    }
    (args.output / "optimizer-policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    (args.output / "design.json").write_text(json.dumps({
        "baseline": "NB-011/NB-012 frozen REVE", "purpose": "selective final-block REVE fine-tuning gate",
        "model": "brain-bzh/reve-base; 21/22 transformer blocks frozen; final block plus linear head trainable",
        "primary_metric": "val/batch_inv_norm_rank_mean",
        "gate": {"operator": ">", "threshold": GATE_THRESHOLD,
                 "reference": "NB-011 frozen REVE final validation + 0.003"},
        "matched_controls": {"seed": 33, "batch_size": 64, "epochs": 5,
                              "max_neuro_hours_per_epoch": 10, "num_workers": 0,
                              "validation": "after epoch 3 and final epoch 5"},
        "test_phase": "disabled",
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
        def on_fit_start(self, trainer, module):
            groups = [{"lr": group["lr"], "n_params": sum(p.numel() for p in group["params"])}
                      for group in trainer.optimizers[0].param_groups]
            event("optimizer", groups=groups,
                  trainable_params=sum(p.numel() for p in module.parameters() if p.requires_grad))

        def on_train_epoch_start(self, trainer, module):
            self.started = time.perf_counter()

        def on_train_epoch_end(self, trainer, module):
            event("epoch", epoch=trainer.current_epoch, step=trainer.global_step,
                  elapsed_s=time.perf_counter() - self.started,
                  head_lr=trainer.optimizers[0].param_groups[0]["lr"],
                  backbone_lr=trainer.optimizers[0].param_groups[1]["lr"])

    def read_validations() -> list[dict[str, float | int | None]]:
        metrics = list((args.output / "runs").glob("*/curves/version_0/metrics.csv"))
        if len(metrics) != 1:
            raise RuntimeError(f"Expected one persisted metrics.csv, found {len(metrics)}")
        with metrics[0].open(newline="", encoding="utf-8") as handle:
            values = [
                {"epoch": min(int(row["epoch"]) + 1, 5), "global_step": int(row["step"]),
                 "val_batch_inv_norm_rank_mean": float(row["val/batch_inv_norm_rank_mean"]),
                 "val_loss": None if not row.get("val/loss") else float(row["val/loss"])}
                for row in csv.DictReader(handle)
                if row.get("val/batch_inv_norm_rank_mean")
            ]
        if not values:
            raise RuntimeError("No persisted validation metrics found; gate decision is unavailable.")
        return values

    old_setup, old_fit, old_test, old_configure = (
        Experiment.setup_trainer, Experiment.fit, Experiment._test, BrainModule.configure_optimizers
    )

    def setup(self, is_test=False, limit_train_batches=None):
        trainer = old_setup(self, is_test=is_test, limit_train_batches=limit_train_batches)
        if not is_test:
            trainer.check_val_every_n_epoch = 3
            for callback in trainer.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.save_weights_only = False
                    callback.save_last = True
            trainer.callbacks.insert(0, Audit())
        return trainer

    def fit(self, trainer, train_loader, valid_loader):
        result = old_fit(self, trainer, train_loader, valid_loader)
        trainer.validate(model=self._brain_module, dataloaders=[valid_loader], verbose=True)
        # A manual validation pass is outside Lightning's scheduled validation
        # loop, so ModelCheckpoint does not see it.  Preserve the exact model
        # state evaluated here under an unambiguous name.  Do not call it
        # ``best``: selection remains an explicit decision in the gate record.
        checkpoint = next(
            (callback for callback in trainer.callbacks if isinstance(callback, ModelCheckpoint)), None
        )
        if checkpoint is None or checkpoint.dirpath is None:
            raise RuntimeError("Manual final validation completed but no checkpoint directory is available")
        final_path = Path(checkpoint.dirpath) / "final-validation.ckpt"
        trainer.save_checkpoint(str(final_path), weights_only=False)
        event("final_validation_checkpoint", path=str(final_path), step=trainer.global_step)
        return result

    def skip_test(self, loaders, best_model_path):
        return {"test_skipped": True}

    def configure_optimizers(self):
        head, backbone = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            (backbone if name.startswith("model.wrapped_model.") else head).append(parameter)
        if not head or not backbone:
            raise RuntimeError(f"Expected trainable head and {LAST_BLOCK} backbone parameters; got head={len(head)}, backbone={len(backbone)}")
        optimizer = torch.optim.AdamW([
            {"params": head, "lr": HEAD_MAX_LR, "weight_decay": 0.0},
            {"params": backbone, "lr": BACKBONE_MAX_LR, "weight_decay": BACKBONE_WEIGHT_DECAY},
        ])
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[HEAD_MAX_LR, BACKBONE_MAX_LR],
            total_steps=self.trainer.estimated_stepping_batches, pct_start=0.1, anneal_strategy="cos",
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    Experiment.setup_trainer, Experiment.fit, Experiment._test = setup, fit, skip_test
    BrainModule.configure_optimizers = configure_optimizers
    try:
        result = experiment.run()
        validations = read_validations()
        best = max(validations, key=lambda row: row["val_batch_inv_norm_rank_mean"])
        decision = "pass" if best["val_batch_inv_norm_rank_mean"] > GATE_THRESHOLD else "reject"
        gate = {"decision": decision, "threshold": GATE_THRESHOLD,
                "frozen_reve_reference": FROZEN_REVE_GATE, "improvement_margin": IMPROVEMENT_MARGIN,
                "validations": validations, "best_validation": best}
        (args.output / "validation-gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        checksums = {str(path): _sha256(path) for path in args.output.rglob("*.ckpt")}
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result,
            "gate": gate, "checkpoints": checksums}, indent=2), encoding="utf-8")
        print(f"NB-016 gate decision: {decision} (best validation={best['val_batch_inv_norm_rank_mean']}, threshold={GATE_THRESHOLD})")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc)}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment.setup_trainer, Experiment.fit, Experiment._test = old_setup, old_fit, old_test
        BrainModule.configure_optimizers = old_configure


if __name__ == "__main__":
    main()
