"""D2: closed-form ridge from the raw (normalized, masked) EEG window to the image target.

No network.  Each window gets exactly the input EEGNet sees in NB-079:
per-window, per-channel standardization over the 120 samples, then the first
24 samples (pre-stimulus) zeroed.  The 24 zeroed samples carry no information,
so the features are the remaining 32 x 96 = 3,072 values, flattened.

The ridge is fitted on the 16 training participants' training images
(about 1.06M windows) by streaming float64 sufficient statistics, so several
ridge strengths are solved from one pass.  Predictions are then written
per window for the four evaluation participants in the
``large_gallery_eval`` format, so ``scripts/lg_heldout.py`` scores them
exactly like a network (one directory per strength, each with
``predictions.npz`` and ``source-split-manifest.json``).

Why: a linear map cannot memorize 16,340 images the way a 1.26M-parameter
network can, so its held-out-image score is a reference for how much the
network adds on new images.  Plan and rules: ``experiments/configs/NB-097.md``.

Data configuration and split come from NB-079's run (as LG-091A), so the
training windows, evaluated participants and gallery are the same.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import joint_holdout  # noqa: F401
from large_gallery_eval import SOURCE_PARQUET, build_eval_manifest
from run_nb002 import _install_windows_resource_shim
from run_nb017 import PerWindowChannelNormalize

REPO = Path(__file__).resolve().parents[1]
NB079_RUN = REPO / "results" / "NB-079" / "20261109T020014284494Z"
NB079_CONFIG = NB079_RUN / "runs" / "nb-079-584be72222deaa4e05b3" / "config.yaml"
NB079_MANIFEST = NB079_RUN / "split-manifest.json"
DEFAULT_SUBJECTS = ["Xu2025Alljoined/13", "Xu2025Alljoined/20", "Xu2025Alljoined/11", "Xu2025Alljoined/5"]
TIME_SAMPLES = 120
TARGET_DIM = 1536


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Accumulator:
    """Float64 streaming sufficient statistics for a centered, standardized ridge."""

    def __init__(self, dim: int, out: int, device: str):
        self.n = 0
        self.sx = torch.zeros(dim, device=device, dtype=torch.float64)
        self.sy = torch.zeros(out, device=device, dtype=torch.float64)
        self.xtx = torch.zeros(dim, dim, device=device, dtype=torch.float64)
        self.xty = torch.zeros(dim, out, device=device, dtype=torch.float64)

    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        # Per-batch products in float32 (a few hundred rows), summed in float64.
        self.n += x.shape[0]
        self.sx += x.sum(0, dtype=torch.float64)
        self.sy += y.sum(0, dtype=torch.float64)
        self.xtx += (x.T @ x).double()
        self.xty += (x.T @ y).double()

    def centered(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mean_x, scale, A, B, mean_y) with A, B the standardized normal-equation terms."""
        n = float(self.n)
        mean_x = self.sx / n
        mean_y = self.sy / n
        xtx_c = self.xtx - n * torch.outer(mean_x, mean_x)
        xty_c = self.xty - n * torch.outer(mean_x, mean_y)
        var_x = (xtx_c.diagonal() / n).clamp_min(1e-12)
        scale = 1.0 / var_x.sqrt()
        a = xtx_c * torch.outer(scale, scale)
        b = xty_c * scale[:, None]
        return mean_x, scale, a, b, mean_y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment-id", default="D2")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subjects", nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--pre-stimulus-mask-samples", type=int, default=24)
    parser.add_argument("--limit-batches", type=int, default=0, help="Smoke test: cap train and validation batches")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
                        help="Ridge strengths relative to the number of training windows (standardized features)")
    args = parser.parse_args()
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = REPO / "results" / args.experiment_id / stamp
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    log = (output / "run.log").open("a", encoding="utf-8", buffering=1)

    class Tee:
        def __init__(self, console):
            self.console = console

        def write(self, text):
            self.console.write(text)
            log.write(text)
            return len(text)

        def flush(self):
            self.console.flush()
            log.flush()

    sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)
    print(f"{args.experiment_id} artifacts: {output}", flush=True)

    import yaml

    base_manifest = json.loads(NB079_MANIFEST.read_text(encoding="utf-8"))
    manifest = build_eval_manifest(base_manifest, SOURCE_PARQUET, args.subjects)
    (output / "eval-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    config = yaml.safe_load(NB079_CONFIG.read_text(encoding="utf-8"))
    if config.get("augmentation") is not None:
        raise RuntimeError("NB-079 config has an augmentation; D2 expects none")
    config["infra"]["folder"] = str(output / "runs")
    config["infra"]["mode"] = "retry"
    config["infra"]["cluster"] = None
    config["eval_only"] = True
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["csv_config"] = None
    config["data"]["num_workers"] = 0
    config["data"]["prefetch_factor"] = None
    config["data"]["persistent_workers"] = False
    config["data"]["batch_size"] = args.batch_size
    config["data"]["val_batch_size"] = args.batch_size
    config["data"]["train_shuffle"] = False
    config["data"]["study"]["steps"]["split"]["manifest_path"] = str(output / "eval-manifest.json")

    _install_windows_resource_shim()
    from neuralbench.main import Experiment

    experiment = Experiment(**config)
    print("Preparing loaders ...", flush=True)
    loaders = experiment.data.prepare()
    channels = list(experiment.data.neuro._channels.keys())
    if len(channels) != 32:
        raise RuntimeError(f"Expected 32 channels, found {len(channels)}: {channels}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    normalize = PerWindowChannelNormalize()
    first = args.pre_stimulus_mask_samples
    dim = 32 * (TIME_SAMPLES - first)

    def features(neuro: torch.Tensor) -> torch.Tensor:
        """(B, 32, 120) -> (B, 3072): standardized per window and channel, pre-stimulus samples dropped."""
        x = neuro.to(device, dtype=torch.float32)
        if x.shape[1:] != (32, TIME_SAMPLES):
            raise RuntimeError(f"Unexpected EEG shape {tuple(x.shape)}")
        return normalize(x)[..., first:].reshape(x.shape[0], -1)

    def target_of(batch) -> torch.Tensor:
        target = batch.data["target"]
        if target.ndim == 3 and target.shape[1] == 1:
            target = target.squeeze(1)
        if target.shape[1] != TARGET_DIM:
            raise RuntimeError(f"Unexpected target shape {tuple(target.shape)}")
        return target

    # ---- training participants: streamed sufficient statistics ----
    acc = Accumulator(dim, TARGET_DIM, device)
    train_loader = loaders["train"]
    print(f"Training windows: {len(train_loader.dataset)}; features {dim}", flush=True)
    started = time.perf_counter()
    with torch.inference_mode():
        for index, batch in enumerate(train_loader):
            if args.limit_batches and index >= args.limit_batches:
                break
            acc.update(features(batch.data["neuro"]), target_of(batch).to(device, dtype=torch.float32))
            if index % 200 == 0:
                print(f"  train batch {index}: {acc.n} windows ({acc.n / (time.perf_counter() - started):.0f}/s)", flush=True)
    train_seconds = time.perf_counter() - started
    print(f"Accumulated {acc.n} training windows in {train_seconds:.0f}s", flush=True)

    # ---- solve every strength (float64, on CPU) ----
    mean_x, scale, a, b, mean_y = (t.cpu() for t in acc.centered())
    n = float(acc.n)
    heads = {}
    for lam in args.lambdas:
        system = a.clone()
        system.diagonal().add_(lam * n)  # lam relative to n: standardized features give diag = n
        w = torch.linalg.solve(system, b)
        # Fold standardization and centering into one affine map: pred = x @ W' + c.
        w_eff = (w * scale[:, None]).float()
        bias = (mean_y - (mean_x * scale) @ w).float()
        heads[lam] = (w_eff.to(device), bias.to(device))
        tag = f"lam{lam:g}"
        print(f"  solved lambda {lam:g}: |W| {float(w.norm()):.3f}", flush=True)
        (output / tag).mkdir()
        torch.save({"lambda": lam, "w": w_eff, "bias": bias, "ch_names": channels,
                    "pre_stimulus_mask_samples": first, "n_train_windows": acc.n,
                    "features": "per-window per-channel standardized, samples [first:120], flattened channel-major"},
                   output / tag / "ridge-head.pt")
    del a, b

    # ---- evaluation participants: one prediction per window, per strength ----
    loader = loaders["val"]
    n_windows = len(loader.dataset)
    print(f"Predicting {n_windows} windows from {manifest['split']['validation_subjects']}", flush=True)
    preds = {lam: np.lib.format.open_memmap(output / f"lam{lam:g}" / "pred.tmp.npy", mode="w+",
                                            dtype=np.float16, shape=(n_windows, TARGET_DIM))
             for lam in args.lambdas}
    subjects: list[str] = []
    filepaths: list[str] = []
    gallery: dict[str, np.ndarray] = {}
    cursor = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if args.limit_batches and index >= args.limit_batches:
                break
            x = features(batch.data["neuro"])
            size = x.shape[0]
            for lam, (w_eff, bias) in heads.items():
                preds[lam][cursor:cursor + size] = (x @ w_eff + bias).cpu().numpy().astype(np.float16)
            target = target_of(batch).float().cpu().numpy()
            for row, segment in enumerate(batch.segments):
                trigger = segment.trigger
                filepath = str(trigger.filepath)
                subjects.append(str(trigger.extra["subject"]))
                filepaths.append(filepath)
                if filepath not in gallery:
                    gallery[filepath] = target[row]
            cursor += size
            if index % 100 == 0:
                print(f"  batch {index}: {cursor}/{n_windows} windows ({cursor / (time.perf_counter() - started):.0f}/s), "
                      f"{len(gallery)} images", flush=True)
    gallery_paths = sorted(gallery)
    gallery_matrix = np.stack([gallery[path] for path in gallery_paths]).astype(np.float32)
    path_to_index = {path: k for k, path in enumerate(gallery_paths)}
    image_index = np.asarray([path_to_index[path] for path in filepaths], dtype=np.int64)
    subject_codes, subject_index = np.unique(np.asarray(subjects), return_inverse=True)
    for lam in args.lambdas:
        run_dir = output / f"lam{lam:g}"
        preds[lam].flush()
        np.savez(run_dir / "predictions.npz", pred=preds[lam][:cursor], image_index=image_index,
                 subject_index=subject_index.astype(np.int64), subjects=subject_codes, gallery=gallery_matrix,
                 gallery_paths=np.asarray(gallery_paths),
                 train_images=np.asarray(sorted(base_manifest["split"]["train_images"])))
        (run_dir / "source-split-manifest.json").write_text(json.dumps(base_manifest, indent=2) + "\n", encoding="utf-8")
        del preds[lam]
        (run_dir / "pred.tmp.npy").unlink()
        print(f"Saved {cursor} predictions to {run_dir / 'predictions.npz'}", flush=True)

    (output / "summary.json").write_text(json.dumps({
        "experiment_id": args.experiment_id,
        "source_config": str(NB079_CONFIG), "source_manifest": str(NB079_MANIFEST),
        "source_manifest_sha256": sha256(NB079_MANIFEST),
        "evaluated_subjects": manifest["split"]["validation_subjects"],
        "channels": channels, "features": dim, "pre_stimulus_mask_samples": first,
        "lambdas": args.lambdas, "n_train_windows": acc.n, "train_seconds": round(train_seconds, 1),
        "n_eval_windows": cursor, "n_gallery": len(gallery_paths), "limit_batches": args.limit_batches,
    }, indent=2) + "\n", encoding="utf-8")
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
