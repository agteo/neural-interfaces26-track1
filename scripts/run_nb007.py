"""NB-007: a short, isolated DataLoader-throughput probe for EEGNet."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from run_nb002 import _install_windows_resource_shim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-007" / stamp
    args.output = args.output.resolve()
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    print(f"NB-007 artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import torch
    import yaml
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from neuralbench.data import Data
    from neuralbench.main import Experiment
    from torch.utils.data import DataLoader

    # This is deliberately a distinct execution setting from NB-006.  It allows
    # TF32 Tensor Core matmuls while preserving float32 model inputs/weights.
    torch.set_float32_matmul_precision("high")

    source = next((repo.parent / "results/neuralbench.main.Experiment.run,1").glob("*be64beec"))
    config = yaml.safe_load((source / "config.yaml").read_text())
    config["infra"]["folder"] = str(args.output / "runs")
    config["infra"]["mode"] = "retry"
    config["seed"] = config["data"]["seed"] = 33
    config["data"]["num_workers"] = 4
    config["data"]["persistent_workers"] = True
    config["data"]["pin_memory"] = True
    config["data"]["prefetch_factor"] = 2
    config["trainer_config"]["n_epochs"] = 3
    config["trainer_config"]["precision"] = "32-true"
    config["trainer_config"]["enable_progress_bar"] = True
    config["validate_before_training"] = False
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}

    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb007-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    (args.output / "resolved-config.yaml").write_text(yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8")
    (args.output / "design.json").write_text(json.dumps({
        "purpose": "Compare cached-data throughput to NB-006; not a model-quality comparison.",
        "baseline": "NB-006, num_workers=0, float32 default matmul precision",
        "changes": {"num_workers": 4, "prefetch_factor": 2, "persistent_workers": True,
                    "pin_memory": True, "float32_matmul_precision": "high"},
        "fixed": {"model": "EEGNet", "seed": 33, "batch_size": 64,
                  "precision": "32-true", "max_neuro_hours_per_epoch": 1,
                  "epochs": 3, "full_validation_each_epoch": True},
        "no_test_evaluation": True,
    }, indent=2), encoding="utf-8")

    events: list[dict[str, object]] = []

    class Timing(Callback):
        def on_train_epoch_start(self, trainer, module):
            self.train_start = time.perf_counter()

        def on_validation_start(self, trainer, module):
            elapsed = time.perf_counter() - self.train_start
            batches = int(trainer.num_training_batches)
            events.append({"phase": "train", "epoch": trainer.current_epoch, "batches": batches,
                           "elapsed_s": elapsed, "batches_per_s": batches / elapsed})

        def on_validation_epoch_start(self, trainer, module):
            self.validation_start = time.perf_counter()

        def on_validation_epoch_end(self, trainer, module):
            elapsed = time.perf_counter() - self.validation_start
            batches = int(trainer.num_val_batches[0])
            events.append({"phase": "validation", "epoch": trainer.current_epoch, "batches": batches,
                           "elapsed_s": elapsed, "batches_per_s": batches / elapsed})
            (args.output / "timing.json").write_text(json.dumps(events, indent=2), encoding="utf-8")

    old_setup = Experiment.setup_trainer
    old_test = Experiment._test
    old_prepare = Data.prepare

    def prepare(self):
        loaders = old_prepare(self)
        # On Windows, each spawned worker receives a serialized copy of this
        # large cached dataset.  Keeping the four training workers alive while
        # also spawning four validation workers exhausts RAM.  The probe is
        # specifically about training-feed throughput, so validate in-process.
        val = loaders["val"]
        loaders["val"] = DataLoader(
            val.dataset,
            collate_fn=val.collate_fn,
            batch_size=val.batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False,
            pin_memory=True,
            generator=val.generator,
        )
        return loaders

    def setup(self, is_test=False, limit_train_batches=None):
        trainer = old_setup(self, is_test=is_test, limit_train_batches=limit_train_batches)
        if not is_test:
            for callback in trainer.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.save_weights_only = False
                    callback.save_last = True
            trainer.callbacks.insert(0, Timing())
        return trainer

    def skip_test(self, loaders, best_model_path):
        return {"test_skipped": True}

    Experiment.setup_trainer = setup
    Experiment._test = skip_test
    Data.prepare = prepare
    try:
        result = experiment.run()
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        Experiment._test = old_test
        Data.prepare = old_prepare


if __name__ == "__main__":
    main()
