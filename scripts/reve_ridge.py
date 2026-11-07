"""Frozen REVE encoder + closed-form ridge head, judged on the large gallery.

This reproduces the organizer's REVE recipe (``competition-kit/tracks/
image_decoding/solvers/reve_probe.py``: 120 Hz window linearly resampled to
200 Hz, per-window per-channel standardization, clamp to +-15, frozen
``brain-bzh/reve-base``, ridge head on the pooled features) under the strict
participant/image split, with two differences that matter for retrieval:

* the ridge is solved in closed form from streamed sufficient statistics, so
  every training window (about one million) contributes and several ridge
  strengths are solved for free; and
* the probe keeps REVE's 32 channel tokens (32 x 512 = 16,384 features)
  instead of averaging them away; a channel-mean (512-d) variant is solved
  alongside for comparison.

Validation participants' features are averaged per (participant, image)
before prediction.  Because the head is linear, that equals averaging the
window predictions, i.e. the sealed subject-aggregated metric exactly.

Outputs: ridge weights for each lambda, a ``predictions.npz`` per lambda in
the ``large_gallery_eval`` format and the corresponding ``scores.json``.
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
import torch.nn.functional as F

import joint_holdout  # noqa: F401
from large_gallery_eval import SOURCE_PARQUET, build_eval_manifest, print_summary, score
from run_nb002 import _install_windows_resource_shim

REPO = Path(__file__).resolve().parents[1]
REVE_SFREQ = 200
REVE_SAMPLES = 200
CLAMP = 15.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Accumulator:
    """Streaming sufficient statistics for a centered, standardized ridge."""

    def __init__(self, dim: int, out: int, device: str):
        self.n = 0
        self.sx = torch.zeros(dim, device=device, dtype=torch.float64)
        self.sxx_diag = torch.zeros(dim, device=device, dtype=torch.float64)
        self.sy = torch.zeros(out, device=device, dtype=torch.float64)
        self.xtx = torch.zeros(dim, dim, device=device, dtype=torch.float32)
        self.xty = torch.zeros(dim, out, device=device, dtype=torch.float32)

    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.float()
        y = y.float()
        self.n += x.shape[0]
        self.sx += x.sum(0).double()
        self.sxx_diag += (x * x).sum(0).double()
        self.sy += y.sum(0).double()
        self.xtx.addmm_(x.T, x)
        self.xty.addmm_(x.T, y)

    def solve(self, lam: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (scale, mean_x, W, mean_y) so that pred = ((x - mean_x) * scale) @ W + mean_y."""
        n = float(self.n)
        mean_x = (self.sx / n).float()
        var_x = (self.sxx_diag / n - (self.sx / n) ** 2).clamp_min(1e-12)
        scale = (1.0 / var_x.sqrt()).float()
        mean_y = (self.sy / n).float()
        xtx_c = self.xtx - n * torch.outer(mean_x, mean_x)
        xty_c = self.xty - n * torch.outer(mean_x, mean_y)
        a = xtx_c * torch.outer(scale, scale)
        b = xty_c * scale[:, None]
        # lam is relative to n: standardized features give diag(XcᵀXc) = n.
        a.diagonal().add_(lam * n)
        w = torch.linalg.solve(a, b)
        return scale, mean_x, w, mean_y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="Strict split manifest (train/validation participants)")
    parser.add_argument("--source-config", type=Path, required=True, help="Run-time NeuralBench config.yaml of a strict EEGNet run (data pipeline)")
    parser.add_argument("--experiment-id", default="RV")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit-batches", type=int, default=0, help="Smoke test: cap train and validation batches")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1, 1.0, 10.0],
                        help="Ridge strengths relative to the number of training windows (standardized features)")
    parser.add_argument("--pooling", choices=("tokens", "channel-mean", "both"), default="both")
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

    base_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest = build_eval_manifest(base_manifest, SOURCE_PARQUET)
    (output / "eval-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    config = yaml.safe_load(args.source_config.read_text(encoding="utf-8"))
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
    from braindecode.models import REVE
    from neuralbench.main import Experiment

    experiment = Experiment(**config)
    print("Preparing loaders ...", flush=True)
    loaders = experiment.data.prepare()
    channels = list(experiment.data.neuro._channels.keys())
    if len(channels) != 32:
        raise RuntimeError(f"Expected 32 channels, found {len(channels)}: {channels}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = REVE.from_pretrained(
        "brain-bzh/reve-base", n_outputs=1, n_chans=32, n_times=REVE_SAMPLES, sfreq=REVE_SFREQ, chs_info=None,
    ).to(device)
    names = [str(name).removeprefix("EEG ").split("-", 1)[0] for name in channels]
    unknown = [name for name in names if name not in model._position_bank.mapping]
    if unknown:
        raise RuntimeError(f"REVE cannot locate channels: {unknown}")
    model.default_pos = model.get_positions(names)
    model.eval().requires_grad_(False)
    print(f"REVE ready on {device}; channels: {names}", flush=True)
    (output / "channels.json").write_text(json.dumps({"ch_names": channels, "reve_names": names}, indent=2) + "\n", encoding="utf-8")

    def encode(neuro: torch.Tensor) -> torch.Tensor:
        """(B, 32, 120) -> (B, 32, 512) REVE channel tokens."""
        x = neuro.to(device, dtype=torch.float32)
        if x.shape[-1] != REVE_SAMPLES:
            x = F.interpolate(x, size=REVE_SAMPLES, mode="linear", align_corners=False)
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        x = ((x - mean) / std).clamp(-CLAMP, CLAMP)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            feats = model(x, return_features=True)["features"]  # (B, C, T', D)
        return feats.float().mean(dim=2)  # one patch per 1-s window -> (B, C, D)

    dim_tokens, dim_mean = 32 * model.embed_dim, model.embed_dim
    acc = {}
    if args.pooling in ("tokens", "both"):
        acc["tokens"] = Accumulator(dim_tokens, 1536, device)
    if args.pooling in ("channel-mean", "both"):
        acc["channel-mean"] = Accumulator(dim_mean, 1536, device)

    def features(tokens: torch.Tensor, kind: str) -> torch.Tensor:
        return tokens.reshape(tokens.shape[0], -1) if kind == "tokens" else tokens.mean(dim=1)

    # ---- training participants: streamed sufficient statistics ----
    started = time.perf_counter()
    train_loader = loaders["train"]
    print(f"Training windows: {len(train_loader.dataset)}", flush=True)
    seen = 0
    with torch.inference_mode():
        for index, batch in enumerate(train_loader):
            if args.limit_batches and index >= args.limit_batches:
                break
            tokens = encode(batch.data["neuro"])
            target = batch.data["target"]
            if target.ndim == 3 and target.shape[1] == 1:
                target = target.squeeze(1)
            target = target.to(device, dtype=torch.float32)
            for kind, accumulator in acc.items():
                accumulator.update(features(tokens, kind), target)
            seen += tokens.shape[0]
            if index % 200 == 0:
                print(f"  train batch {index}: {seen} windows ({seen / (time.perf_counter() - started):.0f}/s)", flush=True)
    print(f"Accumulated {seen} training windows in {time.perf_counter() - started:.0f}s", flush=True)

    # ---- validation participants: features averaged per (participant, image) ----
    val_loader = loaders["val"]
    print(f"Validation windows: {len(val_loader.dataset)}", flush=True)
    subject_of: dict[str, int] = {}
    image_of: dict[str, int] = {}
    gallery: dict[str, np.ndarray] = {}
    query_key: list[int] = []
    sums = {kind: [] for kind in acc}
    key_to_row: dict[int, int] = {}
    counts: list[float] = []
    started = time.perf_counter()
    val_seen = 0
    with torch.inference_mode():
        for index, batch in enumerate(val_loader):
            if args.limit_batches and index >= args.limit_batches:
                break
            tokens = encode(batch.data["neuro"])
            target = batch.data["target"]
            if target.ndim == 3 and target.shape[1] == 1:
                target = target.squeeze(1)
            target = target.float().cpu().numpy()
            feats = {kind: features(tokens, kind).cpu() for kind in acc}
            for row, segment in enumerate(batch.segments):
                trigger = segment.trigger
                filepath = str(trigger.filepath)
                subject = str(trigger.extra["subject"])
                s = subject_of.setdefault(subject, len(subject_of))
                if filepath not in image_of:
                    image_of[filepath] = len(image_of)
                    gallery[filepath] = target[row]
                i = image_of[filepath]
                key = s * 100000 + i
                if key not in key_to_row:
                    key_to_row[key] = len(query_key)
                    query_key.append(key)
                    counts.append(0.0)
                    for kind in acc:
                        sums[kind].append(torch.zeros(feats[kind].shape[1]))
                q = key_to_row[key]
                counts[q] += 1.0
                for kind in acc:
                    sums[kind][q] += feats[kind][row]
            val_seen += tokens.shape[0]
            if index % 200 == 0:
                print(f"  val batch {index}: {val_seen} windows ({val_seen / (time.perf_counter() - started):.0f}/s), {len(query_key)} queries", flush=True)
    print(f"Aggregated {val_seen} validation windows into {len(query_key)} queries", flush=True)
    counts_t = torch.tensor(counts)
    query_key_arr = np.asarray(query_key, dtype=np.int64)
    subject_index = query_key_arr // 100000
    image_index_raw = query_key_arr % 100000
    gallery_paths = sorted(gallery)
    path_to_index = {path: k for k, path in enumerate(gallery_paths)}
    index_to_path = {v: k for k, v in image_of.items()}
    image_index = np.asarray([path_to_index[index_to_path[i]] for i in image_index_raw], dtype=np.int64)
    gallery_matrix = np.stack([gallery[p] for p in gallery_paths]).astype(np.float32)
    subjects = np.asarray([name for name, _ in sorted(subject_of.items(), key=lambda item: item[1])])
    train_images = np.asarray(sorted(base_manifest["split"]["train_images"]))

    results = {}
    for kind, accumulator in acc.items():
        mean_feats = (torch.stack(sums[kind]) / counts_t[:, None]).to(device)
        for lam in args.lambdas:
            scale, mean_x, w, mean_y = accumulator.solve(lam)
            pred = ((mean_feats - mean_x) * scale) @ w + mean_y
            tag = f"{kind}-lam{lam:g}"
            run_dir = output / tag
            run_dir.mkdir()
            np.savez(run_dir / "predictions.npz", pred=pred.cpu().numpy().astype(np.float16),
                     image_index=image_index, subject_index=subject_index, subjects=subjects,
                     gallery=gallery_matrix, gallery_paths=np.asarray(gallery_paths), train_images=train_images)
            torch.save({"kind": kind, "lambda": lam, "scale": scale.cpu(), "mean_x": mean_x.cpu(), "w": w.cpu(),
                        "mean_y": mean_y.cpu(), "ch_names": channels, "reve_names": names,
                        "n_train_windows": accumulator.n}, run_dir / "ridge-head.pt")
            scored = score(run_dir / "predictions.npz", run_dir, device=device)
            agg = scored["variants"]["raw"]["subject_agg"]
            results[tag] = {"top5": agg["top5_acc"], "hits": agg["top5_hits"], "top1": agg["top1_acc"],
                            "inv_norm_rank": agg["inv_norm_rank_mean"], "median_rank": agg["median_rank"]}
            print(f"{tag:24s} Top-5 {100 * agg['top5_acc']:.3f}% ({agg['top5_hits']} hits)  Top-1 {100 * agg['top1_acc']:.3f}%  "
                  f"invNR {agg['inv_norm_rank_mean']:.4f}  median rank {agg['median_rank']:.0f}", flush=True)
            del pred
    (output / "summary.json").write_text(json.dumps({
        "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
        "source_config": str(args.source_config.resolve()),
        "n_train_windows": seen, "n_validation_windows": val_seen, "n_queries": len(query_key),
        "n_gallery": len(gallery_paths), "encoder": "brain-bzh/reve-base frozen; 120->200 Hz linear resample; "
        "per-window standardize; clamp 15; channel tokens", "results": results,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
