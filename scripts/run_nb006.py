"""Instrumented NB-002 control rerun; raw artifacts stay outside the repository."""
from __future__ import annotations

import argparse
import hashlib
import json
import importlib.metadata
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from run_nb002 import _install_windows_resource_shim


class TeeStream:
    """Keep the normal console and a plain-text log without PowerShell piping."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="Optional fresh artifact directory; defaults to a UTC timestamp under ../results/NB-006")
    parser.add_argument("--retry", action="store_true", help="Use NeuralBench retry mode; starts a fresh isolated control, not a checkpoint resume")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results/NB-006" / stamp
    if not args.check_only:
        if (args.output / "status.json").exists():
            raise RuntimeError("Output already contains a run; choose a new output directory.")
        args.output.mkdir(parents=True, exist_ok=True)
        log = (args.output / "training.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = TeeStream(sys.stdout, log)
        sys.stderr = TeeStream(sys.stderr, log)
        print(f"NB-006 artifacts: {args.output}", flush=True)
    _install_windows_resource_shim()
    import numpy as np
    import torch
    import yaml
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from neuralbench.main import Experiment
    from neuralbench.data import Data

    original = next((repo.parent / "results/neuralbench.main.Experiment.run,1").glob("*be64beec"))
    config = yaml.safe_load((original / "config.yaml").read_text())
    config["infra"]["folder"] = str(args.output.resolve() / "runs")
    if args.retry:
        config["infra"]["mode"] = "retry"
    config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}
    config["trainer_config"]["enable_progress_bar"] = False
    experiment = Experiment(**config)
    # Exca's descriptive UID adds ~200 characters. Keep its config-sensitive
    # identity, but use a compact digest in this isolated experiment instance.
    # The template must still reference all three fields required by Exca.
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}nb006-" + digest
    artifact = experiment.infra.uid_folder()
    longest = artifact / "curves/version_0/metrics.csv"
    if sys.platform == "win32" and len(str(longest.resolve())) >= 240:
        raise ValueError(f"Output path is too long for Windows; choose a shorter --output: {longest}")
    assert experiment.seed == experiment.data.seed == 33
    assert experiment.trainer_config.n_epochs == 40
    assert experiment.max_neuro_hours_per_epoch == 1
    assert experiment.trainer_config.monitor == "val/batch_inv_norm_rank_mean"
    if args.check_only:
        # Exercise actual directory creation and CSV logging without preparing
        # data, constructing the model or starting training.
        with tempfile.TemporaryDirectory(prefix="nb006-path-check-", dir=repo) as tmp:
            check_folder = Path(tmp) / experiment.infra.uid()
            check_folder.mkdir(parents=True)
            logger = experiment.csv_config.build(save_dir=check_folder)
            logger.log_metrics({"preflight": 1.0}, step=0)
            logger.save()
            assert (Path(logger.log_dir) / "metrics.csv").is_file()
            for name in ["best.ckpt", "last.ckpt"]:
                (check_folder / name).write_bytes(b"path-check-only")
        print("NB-006 configuration and artifact/CSV path checks passed; no training started.")
        print(f"Artifact path: {artifact}")
        print(f"CSV path length: {len(str(longest.resolve()))} characters")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "status.json"
    if marker.exists():
        raise RuntimeError("Output already contains a run; choose a new output directory.")

    def write_status(status, **extra):
        marker.write_text(json.dumps({"status": status, "updated_utc": datetime.now(timezone.utc).isoformat(), **extra}, indent=2), encoding="utf-8")

    def append_event(event, **extra):
        with (args.output / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": event, "utc": datetime.now(timezone.utc).isoformat(), **extra}) + "\n")

    class Audit(Callback):
        def __init__(self):
            self.presentations = 0

        def on_train_epoch_start(self, trainer, module):
            self.epoch_start = time.perf_counter()

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.presentations += int(batch.data["neuro"].shape[0])

        def on_validation_epoch_end(self, trainer, module):
            append_event("validation", epoch=trainer.current_epoch, step=trainer.global_step,
                         metrics={k: float(v.item()) for k, v in trainer.callback_metrics.items() if v.numel() == 1})

        def on_train_epoch_end(self, trainer, module):
            append_event("train_epoch", epoch=trainer.current_epoch, step=trainer.global_step,
                         presentations=self.presentations, elapsed_s=time.perf_counter()-self.epoch_start,
                         lr=trainer.optimizers[0].param_groups[0]["lr"])
            write_status("training", epoch=trainer.current_epoch, step=trainer.global_step,
                         presentations=self.presentations, artifact=str(experiment.infra.uid_folder()))

        def on_save_checkpoint(self, trainer, module, checkpoint):
            # Extra RNG evidence supplements Lightning's optimizer/scheduler/loop state.
            state = np.random.get_state()
            checkpoint["audit_rng"] = {"python": random.getstate(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(), "numpy": [state[0], state[1].tolist(), *state[2:]],
                "train_loader": trainer.train_dataloader.generator.get_state(),
                "presentations": self.presentations}

    old_setup = Experiment.setup_trainer
    old_fit = Experiment.fit
    old_prepare = Data.prepare

    def prepare(self):
        loaders = old_prepare(self)
        frame = loaders["test"].dataset.triggers
        columns = [c for c in ["timeline", "subject", "start", "duration", "filepath", "split"] if c in frame]
        path = args.output / "test-segments.parquet"
        frame[columns].to_parquet(path, index=True)
        gallery_path = args.output / "test-gallery.json"
        gallery_path.write_text(json.dumps(sorted(frame.filepath.unique().tolist())), encoding="utf-8")
        (args.output / "test-split.json").write_text(json.dumps({
            "segments": len(frame), "subjects": sorted(frame.subject.unique().tolist()),
            "images": int(frame.filepath.nunique()), "batches": len(loaders["test"]),
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "gallery_sha256": hashlib.sha256(gallery_path.read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
        return loaders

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
        manifest = {}
        # Actual prepared training/validation segments passed to fit.
        for name, loader in [("train", train_loader), ("val", valid_loader)]:
            frame = loader.dataset.triggers
            columns = [c for c in ["timeline", "subject", "start", "duration", "filepath", "split"] if c in frame]
            path = args.output / (name + "-segments.parquet")
            frame[columns].to_parquet(path, index=True)
            gallery = sorted(frame.filepath.unique().tolist())
            gallery_path = args.output / (name + "-gallery.json")
            gallery_path.write_text(json.dumps(gallery), encoding="utf-8")
            manifest[name] = {"segments": len(loader.dataset), "batches": len(loader),
                "subjects": sorted(frame.subject.unique().tolist()), "images": len(gallery),
                "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "gallery_sha256": hashlib.sha256(gallery_path.read_bytes()).hexdigest()}
        manifest["train_batch_cap"] = trainer.limit_train_batches
        manifest["expected_updates"] = int(trainer.limit_train_batches) * 40
        (args.output / "split-exposure.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        append_event("fit_start", **manifest)
        return old_fit(self, trainer, train_loader, valid_loader)

    Experiment.setup_trainer = setup
    Experiment.fit = fit
    Data.prepare = prepare
    (args.output / "resolved-config.yaml").write_text(yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8")
    (args.output / "launcher.py").write_bytes(Path(__file__).read_bytes())
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    (args.output / "package-versions.txt").write_text("\n".join(packages), encoding="utf-8")
    commit = subprocess.check_output(["git", "-c", f"safe.directory={repo.as_posix()}", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    (args.output / "project-commit.txt").write_text(commit + "\n", encoding="utf-8")
    hashes = {}
    for package in ["neuralbench", "neuralset", "neuraltrain", "neuralfetch"]:
        for path in (repo / ".venv/Lib/site-packages" / package).rglob("*.py"):
            hashes[str(path.relative_to(repo / ".venv/Lib/site-packages"))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "source-hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    write_status("preparing", artifact=str(experiment.infra.uid_folder()))
    try:
        result = experiment.run()
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        checkpoints = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.rglob("*.ckpt")}
        write_status("completed", result=result, checkpoints=checkpoints)
    except BaseException as exc:
        write_status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
