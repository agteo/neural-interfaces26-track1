"""Large-gallery retrieval evaluation for held-out Xu2025 participants.

The sealed leaderboard ranks each (participant, image) query against a gallery
of tens of thousands of images.  The strict 200-image validation cells cannot
see that regime.  This tool evaluates a retained checkpoint on the held-out
*validation participants* of its own split manifest, but over **every** image
those participants viewed (16,740 unique images: 16,540 ``stim_train`` plus
200 ``stim_test``), and scores with the exact Codabench ``objective.py`` logic:

1. candidates = unique target embeddings of the evaluated windows;
2. window-level Top-k on L2-normalized cosine similarity;
3. subject-aggregated Top-k: average raw predictions over repeated
   presentations within (participant, image), L2-normalize, rank.

It also reports inverse normalized rank, median rank and Top-1%, and scores
several stateless *centering* variants (subtract a fixed training-target mean
before the output is returned) so step 3 can be judged without re-running the
model.  Predictions and the per-image gallery are saved so other post-hoc
variants (ensembles, other centering vectors) can be scored offline.

The training participants and the reserved test participants are never
loaded; only the manifest's validation participants are evaluated.

Usage (collect + score):

    python scripts/large_gallery_eval.py --checkpoint <selected.ckpt> \
        --per-window-channel-normalize --pre-stimulus-mask-samples 24 \
        --experiment-id LG-078

Score an existing prediction file again (for example with another centering
vector):

    python scripts/large_gallery_eval.py --score-only <artifact-dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import joint_holdout  # noqa: F401 - registers the manifest split transform
from run_nb002 import _install_windows_resource_shim
from run_nb017 import (
    EXPECTED_TIME_SAMPLES,
    MultiPositiveInfoNCELoss,
    PerWindowChannelNormalize,
    PreStimulusZeroMask,
    SourceSubjectAdversary,
    time_shift_edge,
)


REPO = Path(__file__).resolve().parents[1]
SOURCE_PARQUET = REPO.parent / "cache/name=Xu2025Alljoined-b7782d64/cache/data/__exca_no_input__-3a94afcb.parquet"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #

def build_eval_manifest(base_manifest: dict, source: Path, subjects: list[str] | None = None) -> dict:
    """Validation participants x all images; train/test cells copied from the base manifest.

    The train cell is kept identical so NeuralBench can still build its (never
    iterated) train loader and the brain model from it.  The test cell is kept
    only so the test partition is non-empty; it is never loaded here.
    """
    events = pd.read_parquet(source)
    images = events.loc[
        (events["type"] == "Image") & events["label"].isin(["stim_train", "stim_test"]),
        ["subject", "filepath", "label"],
    ].copy()
    split = base_manifest["split"]
    all_images = sorted(set(split["train_images"]) | set(split["validation_images"]) | set(split["test_images"]))
    if len(all_images) != 16740:
        raise RuntimeError(f"Expected 16,740 Xu2025 images, found {len(all_images)}")
    eval_subjects = sorted(subjects or split["validation_subjects"])
    if set(eval_subjects) & set(split["train_subjects"]):
        raise RuntimeError("Refusing to evaluate on a training participant")
    # The test cell only keeps NeuralBench's test partition non-empty; it is
    # never loaded.  When reserved test participants are evaluated (LG-091),
    # they leave it, and if none remain a training participant x the test
    # images stands in (those events are not training events: test images are
    # never training images).
    test_subjects = [s for s in split["test_subjects"] if s not in eval_subjects] or sorted(split["train_subjects"])[:1]
    assignments = {
        "train": images.subject.isin(split["train_subjects"]) & images.filepath.isin(split["train_images"]),
        "val": images.subject.isin(eval_subjects) & images.filepath.isin(all_images),
        "test": images.subject.isin(test_subjects) & images.filepath.isin(split["test_images"]),
    }
    return {
        "schema_version": 1,
        "purpose": "large-gallery evaluation: held-out validation participants x all Xu2025 images",
        "source_metadata": str(source.resolve()),
        "source_metadata_sha256": sha256(source),
        "base_manifest_validation_subjects": split["validation_subjects"],
        "split": {
            "train_subjects": split["train_subjects"],
            "validation_subjects": eval_subjects,
            "test_subjects": test_subjects,
            "train_images": split["train_images"],
            "validation_images": all_images,
            "test_images": split["test_images"],
        },
        "audit": {
            "expected_image_events": {name: int(mask.sum()) for name, mask in assignments.items()},
            "subjects": {"train": len(split["train_subjects"]), "val": len(eval_subjects), "test": len(test_subjects)},
            "images": {"train": len(split["train_images"]), "val": len(all_images), "test": len(split["test_images"])},
            "overlap": {"participants": 0, "images": "val gallery deliberately contains train and test images"},
        },
    }


# --------------------------------------------------------------------------- #
# Prediction collection
# --------------------------------------------------------------------------- #

def collect(args: argparse.Namespace, output: Path) -> Path:
    checkpoint = args.checkpoint.resolve()
    # --config-from: evaluate these weights with another run's Xu2025 data
    # configuration (e.g. a network pretrained on a different study).
    config_anchor = args.config_from.resolve() if args.config_from else checkpoint
    source_config = config_anchor.parent / "config.yaml"
    if not source_config.is_file():
        source_config = config_anchor.parent.parent / "config.yaml"
    source_root = source_config.parent.parent.parent
    source_manifest = source_root / "split-manifest.json"
    if not source_config.is_file() or not source_manifest.is_file():
        raise FileNotFoundError("Run-time config.yaml and split-manifest.json must accompany the checkpoint")
    import yaml

    config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    base_manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    manifest = build_eval_manifest(base_manifest, SOURCE_PARQUET, args.subjects)
    (output / "eval-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "source-split-manifest.json").write_text(json.dumps(base_manifest, indent=2) + "\n", encoding="utf-8")

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    loss_keys = [key for key in state["state_dict"] if key.startswith("loss.")]
    adversary_keys = [key for key in state["state_dict"] if key.startswith("subject_adversary.")]

    _install_windows_resource_shim()
    from neuralbench.main import Experiment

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
    config["data"]["study"]["steps"]["split"]["manifest_path"] = str(output / "eval-manifest.json")
    if args.batch_size:
        config["data"]["val_batch_size"] = args.batch_size
    experiment = Experiment(**config)

    print("Preparing loaders ...", flush=True)
    loaders = experiment.data.prepare()
    experiment.prepare_pl_module(loaders["train"], loaders["val"])
    module = experiment._brain_module
    assert module is not None
    if args.objective == "multi-positive-infonce":
        module.loss = MultiPositiveInfoNCELoss(temperature=args.contrastive_temperature)
    if args.subject_adversary_hidden_width is not None:
        module.subject_adversary = SourceSubjectAdversary(1536, args.subject_adversary_hidden_width, 16)
    missing, unexpected = module.load_state_dict(state["state_dict"], strict=False)
    missing = [key for key in missing if not key.startswith(("metrics.", "test_full"))]
    # NB-113's training-only auxiliary head lives outside model.* and is never used for prediction.
    unexpected = [key for key in unexpected if not key.startswith("aux_head.")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint/model mismatch. missing={missing} unexpected={unexpected}")
    channels = list(experiment.data.neuro._channels.keys())
    if args.config_from:
        from run_nb017 import _init_channel_names
        trained = _init_channel_names(checkpoint)
        if trained is None or [str(c) for c in channels] != list(trained):
            raise RuntimeError(f"--config-from channel order {channels} does not match the checkpoint's recorded order {trained}")
    permutation = None
    if args.channel_order == "alphabetical":
        permutation = torch.tensor(sorted(range(len(channels)), key=lambda i: channels[i].lower()))
    elif args.channel_order.startswith("random:"):
        gen = torch.Generator().manual_seed(int(args.channel_order.split(":", 1)[1]))
        permutation = torch.randperm(len(channels), generator=gen)
    elif args.channel_order != "native":
        raise ValueError("--channel-order must be native, alphabetical or random:<seed>")
    if permutation is not None:
        print("Channel order presented to the model:", [channels[i] for i in permutation.tolist()], flush=True)
    tta_shifts = args.tta_shifts or [0]
    current_shift = {"samples": 0}
    repeat_sums = repeat_counts = None
    group_id: dict[tuple[str, str], int] = {}

    def group_key(segment) -> tuple[str, str]:
        return str(segment.trigger.extra["subject"]), str(segment.trigger.filepath)

    if args.input_average_repeats:
        if not args.per_window_channel_normalize or args.tta_shifts or permutation is not None or args.common_average_reference:
            raise SystemExit("--input-average-repeats needs --per-window-channel-normalize and no shifts, permutation or CAR")
        for segment in loaders["val"].dataset.segments:
            group_id.setdefault(group_key(segment), len(group_id))
        standardize = PerWindowChannelNormalize()
        print(f"D1 pass 1: summing standardized repeats into {len(group_id)} groups", flush=True)
        for index, batch in enumerate(loaders["val"]):
            if args.limit_batches and index >= args.limit_batches:
                break
            neuro = standardize(batch.data["neuro"].float())
            if repeat_sums is None:
                repeat_sums = torch.zeros((len(group_id), *neuro.shape[1:]), dtype=torch.float32)
                repeat_counts = torch.zeros(len(group_id), dtype=torch.float32)
            rows = torch.tensor([group_id[group_key(segment)] for segment in batch.segments])
            repeat_sums.index_add_(0, rows, neuro)
            repeat_counts.index_add_(0, rows, torch.ones(len(rows)))
        assert repeat_counts is not None
        repeat_counts.clamp_(min=1)
        print(f"D1 pass 1 done: mean {float(repeat_counts.mean()):.2f} repeats per group", flush=True)
    if args.input_average_repeats or args.per_window_channel_normalize or args.pre_stimulus_mask_samples or permutation is not None or args.common_average_reference or args.tta_shifts:
        normalizer = PerWindowChannelNormalize() if args.per_window_channel_normalize else None
        mask = PreStimulusZeroMask(args.pre_stimulus_mask_samples, args.expected_time_samples) if args.pre_stimulus_mask_samples else None
        original_forward_inputs = module._forward_inputs

        def transformed_forward_inputs(self, batch):
            inputs = original_forward_inputs(batch)
            neuro = inputs[self._input_name]
            if repeat_sums is not None:
                # D1: replace each window by its group's mean of standardized repeats.
                rows = torch.tensor([group_id[group_key(segment)] for segment in batch.segments])
                neuro = (repeat_sums[rows] / repeat_counts[rows, None, None]).to(neuro.device, neuro.dtype)
            if current_shift["samples"]:
                # Prediction-time shift averaging: shift the preprocessed window
                # (edge-replicated) before the stateless normalization and mask.
                neuro = time_shift_edge(neuro, current_shift["samples"])
            if permutation is not None:
                # Simulate a cohort whose electrodes arrive in a different order.
                neuro = neuro[:, permutation.to(neuro.device), :]
            if args.common_average_reference:
                neuro = neuro - neuro.mean(dim=1, keepdim=True)
            if normalizer is not None:
                neuro = normalizer(neuro)
            if mask is not None:
                neuro = mask(neuro)
            inputs[self._input_name] = neuro
            return inputs

        module._forward_inputs = MethodType(transformed_forward_inputs, module)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    module.to(device).eval()
    bn_layers = []
    if args.bn_batch_stats:
        # Batch statistics without touching the stored running averages: in
        # training mode with track_running_stats=False, BatchNorm passes no
        # buffers to F.batch_norm, so it normalizes with the batch and updates
        # nothing.  Dropout stays in eval mode.
        for layer in module.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.train()
                layer.track_running_stats = False
                bn_layers.append(layer)
        if not bn_layers:
            raise RuntimeError("--bn-batch-stats: the model has no BatchNorm layers")
        print(f"Prediction-time BatchNorm batch statistics in {len(bn_layers)} layers", flush=True)
    loader = loaders["val"]
    n_windows = len(loader.dataset)
    window_order = None
    if args.shuffle_windows:
        # Mixed-participant batches, as the platform's predict() receives.  A
        # fixed permutation is used and the outputs are put back into the
        # unshuffled order afterwards, so rows (and lg_heldout.py's repeat
        # groups) line up exactly with an unshuffled evaluation.
        window_order = torch.randperm(n_windows, generator=torch.Generator().manual_seed(0))
        loader = torch.utils.data.DataLoader(
            loader.dataset, batch_size=args.batch_size, sampler=window_order.tolist(),
            collate_fn=loader.collate_fn, num_workers=0,
        )
        print(f"Shuffled windows across participants into batches of {args.batch_size} (permutation seed 0)", flush=True)
    print(f"Evaluating {n_windows} windows from {manifest['split']['validation_subjects']} on {device}", flush=True)

    preds = np.empty((n_windows, 1536), dtype=np.float16)
    shift_preds = None
    if args.tta_shifts:
        # One float16 prediction per window per shift, on disk, so any subset of
        # shifts can be scored later (scripts/lg_compare.py NAME=DIR@s1,s2).
        shift_preds = np.lib.format.open_memmap(
            output / "tta-pred-shifts.npy", mode="w+", dtype=np.float16, shape=(len(tta_shifts), n_windows, 1536)
        )
        print(f"Prediction-time shifts {tta_shifts}: {len(tta_shifts)} forward passes per batch", flush=True)
    subjects: list[str] = []
    filepaths: list[str] = []
    gallery: dict[str, np.ndarray] = {}
    cursor = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if args.limit_batches and index >= args.limit_batches:
                break
            batch = batch.to(device)
            total = None
            for shift_row, shift in enumerate(tta_shifts):
                current_shift["samples"] = shift
                shifted = module.model_forward(batch)
                if shifted.ndim != 2 or shifted.shape[1] != 1536:
                    raise RuntimeError(f"Unexpected prediction shape {tuple(shifted.shape)}")
                if shift_preds is not None:
                    shift_preds[shift_row, cursor:cursor + shifted.shape[0]] = shifted.float().cpu().numpy().astype(np.float16)
                total = shifted.float() if total is None else total + shifted.float()
            current_shift["samples"] = 0
            assert total is not None
            pred = total / len(tta_shifts)
            target = batch.data["target"]
            if target.ndim == 3 and target.shape[1] == 1:
                target = target.squeeze(1)
            target = target.float().cpu().numpy()
            size = pred.shape[0]
            preds[cursor:cursor + size] = pred.float().cpu().numpy().astype(np.float16)
            cursor += size
            for row, segment in enumerate(batch.segments):
                trigger = segment.trigger
                filepath = str(trigger.filepath)
                subjects.append(str(trigger.extra["subject"]))
                filepaths.append(filepath)
                if filepath not in gallery:
                    gallery[filepath] = target[row]
                elif index < 5 and not np.allclose(gallery[filepath], target[row], atol=1e-5):
                    raise RuntimeError(f"Inconsistent target embedding for {filepath}")
            if index % 200 == 0:
                rate = cursor / max(time.perf_counter() - started, 1e-9)
                print(f"  batch {index}: {cursor}/{n_windows} windows ({rate:.0f}/s), {len(gallery)} images", flush=True)
    preds = preds[:cursor]
    if window_order is not None:
        if cursor != n_windows:
            raise RuntimeError("--shuffle-windows needs a complete pass (no --limit-batches) to restore the row order")
        if shift_preds is not None:
            raise RuntimeError("--shuffle-windows is not combined with --tta-shifts")
        restore = torch.argsort(window_order).numpy()
        preds = preds[restore]
        subjects = [subjects[i] for i in restore]
        filepaths = [filepaths[i] for i in restore]
    if shift_preds is not None:
        shift_preds.flush()
    gallery_paths = sorted(gallery)
    gallery_matrix = np.stack([gallery[path] for path in gallery_paths]).astype(np.float32)
    path_to_index = {path: index for index, path in enumerate(gallery_paths)}
    image_index = np.asarray([path_to_index[path] for path in filepaths], dtype=np.int64)
    subject_codes, subject_index = np.unique(np.asarray(subjects), return_inverse=True)
    prediction_file = output / "predictions.npz"
    np.savez(
        prediction_file,
        pred=preds,
        image_index=image_index,
        subject_index=subject_index.astype(np.int64),
        subjects=subject_codes,
        gallery=gallery_matrix,
        gallery_paths=np.asarray(gallery_paths),
        train_images=np.asarray(sorted(base_manifest["split"]["train_images"])),
    )
    print(f"Saved {cursor} predictions and a {len(gallery_paths)}-image gallery to {prediction_file}", flush=True)
    (output / "collection.json").write_text(json.dumps({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch": state.get("epoch"),
        "checkpoint_step": state.get("global_step"),
        "source_runtime_config": str(source_config),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256(source_manifest),
        "loss_state_keys": loss_keys,
        "adversary_keys": len(adversary_keys),
        "per_window_channel_normalize": args.per_window_channel_normalize,
        "pre_stimulus_mask_samples": args.pre_stimulus_mask_samples,
        "channel_order": args.channel_order,
        "channels_native": channels,
        "channels_presented": channels if permutation is None else [channels[i] for i in permutation.tolist()],
        "common_average_reference": args.common_average_reference,
        "tta_shifts": args.tta_shifts or None,
        "input_average_repeats": bool(args.input_average_repeats),
        "shuffle_windows": bool(args.shuffle_windows),
        "bn_batch_stats": len(bn_layers) if args.bn_batch_stats else None,
        "eval_batch_size": args.batch_size,
        "tta_policy": None if not args.tta_shifts else "mean of raw predictions over edge-replicated time shifts of each window, before normalization and mask; stateless",
        "evaluated_subjects": manifest["split"]["validation_subjects"],
        "n_windows": int(cursor),
        "n_gallery_images": len(gallery_paths),
        "seconds": time.perf_counter() - started,
    }, indent=2) + "\n", encoding="utf-8")
    return prediction_file


# --------------------------------------------------------------------------- #
# Scoring (mirrors competition-kit/tracks/image_decoding/objective.py)
# --------------------------------------------------------------------------- #

def _ranks(queries: torch.Tensor, gallery: torch.Tensor, true_index: torch.Tensor, chunk: int = 2048) -> np.ndarray:
    """0-based rank of the true gallery item for each L2-normalized query (ties count against us)."""
    out = np.empty(len(queries), dtype=np.int64)
    gallery_t = gallery.T.contiguous()
    for start in range(0, len(queries), chunk):
        q = queries[start:start + chunk]
        scores = q @ gallery_t
        true = scores.gather(1, true_index[start:start + chunk, None])
        if not torch.isfinite(true).all():
            raise RuntimeError("Non-finite query/gallery similarity")
        out[start:start + chunk] = (scores >= true).sum(dim=1).cpu().numpy() - 1
    return out


def _metrics(ranks: np.ndarray, n_candidates: int) -> dict:
    ranks = ranks.astype(np.float64)
    inv_norm = 1.0 - ranks / max(n_candidates - 1, 1)
    return {
        "n_queries": int(len(ranks)),
        "n_candidates": int(n_candidates),
        "top1_acc": float((ranks < 1).mean()),
        "top5_acc": float((ranks < 5).mean()),
        "top5_hits": int((ranks < 5).sum()),
        "top1pct_acc": float((ranks < max(1, round(0.01 * n_candidates))).mean()),
        "inv_norm_rank_mean": float(inv_norm.mean()),
        "inv_norm_rank_median": float(np.median(inv_norm)),
        "median_rank": float(np.median(ranks) + 1),
        "chance_top5": 5.0 / n_candidates,
    }


def score(prediction_file: Path, output: Path, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(prediction_file, allow_pickle=False)
    pred = torch.from_numpy(data["pred"].astype(np.float32)).to(device)
    image_index = torch.from_numpy(data["image_index"]).to(device)
    subject_index = torch.from_numpy(data["subject_index"]).to(device)
    gallery = torch.from_numpy(data["gallery"]).to(device)
    gallery_paths = data["gallery_paths"]
    train_images = set(data["train_images"].tolist())
    gallery_norm = F.normalize(gallery, dim=-1)
    # Centering vector: mean of the L2-normalized *training-image* targets only,
    # so a submission could ship it legally (no held-out gallery statistics).
    train_mask = torch.tensor([path in train_images for path in gallery_paths], device=device)
    if train_mask.sum() < 100:
        print("WARNING: fewer than 100 training images in the gallery; centering uses the whole gallery mean")
        train_mask = torch.ones_like(train_mask)
    mu = gallery_norm[train_mask].mean(dim=0)
    mu_unit = F.normalize(mu, dim=0)

    # Subject-aggregated queries: mean of raw predictions per (subject, image).
    key = subject_index * len(gallery_paths) + image_index
    unique_keys, inverse = torch.unique(key, return_inverse=True)
    sums = torch.zeros(len(unique_keys), pred.shape[1], device=device).index_add_(0, inverse, pred)
    counts = torch.zeros(len(unique_keys), device=device).index_add_(0, inverse, torch.ones(len(pred), device=device))
    agg_pred = sums / counts[:, None]
    agg_image = unique_keys % len(gallery_paths)

    def variants(p: torch.Tensor) -> dict[str, torch.Tensor]:
        pn = F.normalize(p, dim=-1)
        return {
            "raw": pn,
            "center_mu": F.normalize(pn - mu, dim=-1),
            "center_half_mu": F.normalize(pn - 0.5 * mu, dim=-1),
            "project_out_mu": F.normalize(pn - (pn @ mu_unit)[:, None] * mu_unit, dim=-1),
        }

    results: dict = {
        "n_windows": int(len(pred)),
        "n_subject_image_queries": int(len(unique_keys)),
        "n_candidates": int(len(gallery_paths)),
        "mu_norm": float(mu.norm()),
        "mean_pred_cosine_with_mu": float((F.normalize(pred, dim=-1) @ mu_unit).mean()),
        "repeats_per_query_mean": float(counts.mean()),
        "variants": {},
    }
    for level, (p, idx) in {"window": (pred, image_index), "subject_agg": (agg_pred, agg_image)}.items():
        for name, q in variants(p).items():
            ranks = _ranks(q, gallery_norm, idx)
            results["variants"].setdefault(name, {})[level] = _metrics(ranks, len(gallery_paths))
    # Diagnostic only (not submittable): centering both sides shows the ceiling
    # of hub removal when the gallery itself is centered.
    gallery_centered = F.normalize(gallery_norm - mu, dim=-1)
    for level, (p, idx) in {"window": (pred, image_index), "subject_agg": (agg_pred, agg_image)}.items():
        q = F.normalize(F.normalize(p, dim=-1) - mu, dim=-1)
        ranks = _ranks(q, gallery_centered, idx)
        results["variants"].setdefault("diagnostic_center_both_sides", {})[level] = _metrics(ranks, len(gallery_paths))
    # Gallery hubness: how often each image appears in the raw top-5 of subject-agg queries.
    q = F.normalize(agg_pred, dim=-1)
    hub_counts = torch.zeros(len(gallery_paths), device=device)
    for start in range(0, len(q), 2048):
        top = (q[start:start + 2048] @ gallery_norm.T).topk(5, dim=1).indices.reshape(-1)
        hub_counts.index_add_(0, top, torch.ones(len(top), device=device))
    hub_sorted = hub_counts.sort(descending=True).values
    results["hubness_raw_subject_agg"] = {
        "share_of_top5_slots_taken_by_10_most_frequent_images": float(hub_sorted[:10].sum() / hub_counts.sum()),
        "share_of_top5_slots_taken_by_100_most_frequent_images": float(hub_sorted[:100].sum() / hub_counts.sum()),
        "images_never_retrieved": int((hub_counts == 0).sum()),
    }
    (output / "scores.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def print_summary(results: dict) -> None:
    print(f"\nqueries: {results['n_subject_image_queries']} subject-image, {results['n_windows']} windows; "
          f"gallery: {results['n_candidates']} (chance Top-5 = {5 / results['n_candidates']:.5f})")
    print(f"|mu| = {results['mu_norm']:.3f}; mean cos(pred, mu) = {results['mean_pred_cosine_with_mu']:.3f}")
    print(f"hubness: 10 images take {100 * results['hubness_raw_subject_agg']['share_of_top5_slots_taken_by_10_most_frequent_images']:.1f}% "
          f"of raw Top-5 slots; {results['hubness_raw_subject_agg']['images_never_retrieved']} images never retrieved")
    header = f"{'variant':30s} {'level':12s} {'Top-5':>8s} {'hits':>6s} {'Top-1':>8s} {'Top-1%':>8s} {'invNR':>7s} {'medRank':>8s}"
    print(header)
    for name, levels in results["variants"].items():
        for level, m in levels.items():
            print(f"{name:30s} {level:12s} {100 * m['top5_acc']:8.3f} {m['top5_hits']:6d} {100 * m['top1_acc']:8.3f} "
                  f"{100 * m['top1pct_acc']:8.2f} {m['inv_norm_rank_mean']:7.4f} {m['median_rank']:8.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="Retained strict-run checkpoint (selected.ckpt or a candidate)")
    parser.add_argument("--config-from", type=Path,
                        help="Checkpoint of a Xu2025 run whose config.yaml and split manifest define the evaluation data "
                             "(default: the --checkpoint's own run); its architecture must match the weights")
    parser.add_argument("--score-only", type=Path, help="Existing artifact directory with predictions.npz; re-score only")
    parser.add_argument("--experiment-id", default="LG", help="Artifact identifier under results/")
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    parser.add_argument("--subjects", nargs="*", help="Override evaluated participants (must not be training participants)")
    parser.add_argument("--pre-stimulus-mask-samples", type=int, default=0)
    parser.add_argument("--per-window-channel-normalize", action="store_true")
    parser.add_argument("--expected-time-samples", type=int, default=EXPECTED_TIME_SAMPLES)
    parser.add_argument("--subject-adversary-hidden-width", type=int)
    parser.add_argument("--objective", choices=("clip-single-positive", "multi-positive-infonce", "gallery-infonce"),
                        default="clip-single-positive")
    parser.add_argument("--contrastive-temperature", type=float, default=0.07)
    parser.add_argument("--batch-size", type=int, default=256, help="Evaluation batch size")
    parser.add_argument("--channel-order", default="native",
                        help="Sensitivity test: present channels in 'native', 'alphabetical' or 'random:<seed>' order")
    parser.add_argument("--common-average-reference", action="store_true",
                        help="Sensitivity test: subtract the across-channel mean per sample before normalization")
    parser.add_argument("--tta-shifts", type=int, nargs="+",
                        help="Prediction-time shift averaging: average raw predictions over these sample shifts "
                             "(e.g. -2 -1 0 1 2); per-shift predictions are kept in tta-pred-shifts.npy")
    parser.add_argument("--input-average-repeats", action="store_true",
                        help="Diagnostic D1 (NB-092): feed every window the mean of its (participant, image)'s "
                             "per-window-standardized repeats instead of its own trial; two passes over the data")
    parser.add_argument("--shuffle-windows", action="store_true",
                        help="Shuffle evaluation windows across participants (as the platform's predict batches are); "
                             "rows stay aligned because participant and image are recorded per batch")
    parser.add_argument("--bn-batch-stats", action="store_true",
                        help="Prediction-time BatchNorm: normalize with the current batch's statistics instead of the "
                             "stored running averages (buffers untouched); use with --shuffle-windows --batch-size 64")
    parser.add_argument("--limit-batches", type=int, default=0, help="Smoke test: stop after this many batches")
    args = parser.parse_args()
    if args.score_only is not None:
        output = args.score_only.resolve()
        results = score(output / "predictions.npz", output)
        print_summary(results)
        return
    if args.checkpoint is None:
        raise SystemExit("--checkpoint or --score-only is required")
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = REPO / "results" / args.experiment_id / stamp
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    log = (output / "evaluation.log").open("a", encoding="utf-8", buffering=1)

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
    prediction_file = collect(args, output)
    results = score(prediction_file, output)
    print_summary(results)


if __name__ == "__main__":
    main()
