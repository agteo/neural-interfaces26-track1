"""NB-017: EEGNet screen with disjoint participants and image galleries.

This is a fresh evaluation baseline, not a direct score comparison to NB-015.
It uses 16 train participants and images, two validation participants and a
separate 200-image validation gallery, and two test participants with the
public 200-image test gallery.  The test loader is deliberately disabled.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
import time
from types import MethodType
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from joint_holdout import JointParticipantImageHoldout  # registers the transform
from run_nb002 import _install_windows_resource_shim


DEFAULT_SPLIT_SEED = 33
DEFAULT_DATA_SEED = 33
VALIDATION_GALLERY_SIZE = 200
EXPECTED_TIME_SAMPLES = 120


class _GradientReversal(torch.autograd.Function):
    """Identity in the forward pass; reverse encoder gradients on backward."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, strength: float) -> torch.Tensor:
        ctx.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        return gradient.neg().mul(ctx.strength), None


def reverse_gradient(inputs: torch.Tensor, strength: float) -> torch.Tensor:
    return _GradientReversal.apply(inputs, strength)


class SourceSubjectAdversary(nn.Module):
    """Predict source participant from an embedding behind gradient reversal.

    Its classifier learns to recognize source participants while the EEG model
    receives the reversed, scaled gradient and is therefore encouraged not to
    encode source-specific information.  It is used only by ``training_step``;
    neither validation nor inference requires an identity input.
    """

    def __init__(self, embedding_width: int, hidden_width: int, n_subjects: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embedding_width),
            nn.Linear(embedding_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, n_subjects),
        )

    def forward(self, embedding: torch.Tensor, strength: float) -> torch.Tensor:
        return self.net(reverse_gradient(embedding, strength))


class PreStimulusZeroMask(nn.Module):
    """Remove a fixed leading segment without changing the EEG input shape.

    The Track 1 epoch has 120 samples spanning -0.2 to +0.8 seconds.  This is
    deliberately applied after the dataset's existing preprocessing, to every
    forward pass (train, validation, and retrieval), so it tests the value of
    pre-stimulus signal without changing baseline correction or model shape.
    """

    def __init__(self, masked_samples: int, expected_time_samples: int = EXPECTED_TIME_SAMPLES):
        super().__init__()
        if not 0 <= masked_samples < expected_time_samples:
            raise ValueError("Masked samples must be in [0, expected_time_samples)")
        self.masked_samples = masked_samples
        self.expected_time_samples = expected_time_samples

    def forward(self, neuro: torch.Tensor) -> torch.Tensor:
        if neuro.ndim != 3:
            raise ValueError(
                f"Expected EEG tensor shaped (batch, channels, time), got {tuple(neuro.shape)}"
            )
        if neuro.shape[-1] != self.expected_time_samples:
            raise ValueError(
                f"Expected {self.expected_time_samples} EEG time samples, got {neuro.shape[-1]}"
            )
        if self.masked_samples == 0:
            return neuro
        masked = neuro.clone()
        masked[..., : self.masked_samples] = 0
        return masked


class PerWindowChannelNormalize(nn.Module):
    """Stateless temporal standardization for every channel in every EEG window."""

    def __init__(self, std_floor: float = 1e-4):
        super().__init__()
        self.std_floor = std_floor

    def forward(self, neuro: torch.Tensor) -> torch.Tensor:
        if neuro.ndim != 3:
            raise ValueError(
                f"Expected EEG tensor shaped (batch, channels, time), got {tuple(neuro.shape)}"
            )
        mean = neuro.mean(dim=-1, keepdim=True)
        std = neuro.std(dim=-1, keepdim=True, unbiased=False).clamp_min(self.std_floor)
        return (neuro - mean) / std


class ChannelDropout(nn.Module):
    """Zero whole EEG channels independently for every training example.

    Input is expected to be ``(batch, channels, time)``. The mask is expanded
    over time, so a selected channel is absent for the complete EEG window.
    This module has no parameters and is invoked by ``BrainModule`` only while
    that module is in training mode.
    """

    def __init__(self, probability: float):
        super().__init__()
        if not 0.0 < probability < 1.0:
            raise ValueError("Channel dropout probability must be in (0, 1)")
        self.probability = probability

    def forward(self, neuro: torch.Tensor) -> torch.Tensor:
        if neuro.ndim != 3:
            raise ValueError(
                f"Expected EEG tensor shaped (batch, channels, time), got {tuple(neuro.shape)}"
            )
        keep = torch.rand(neuro.shape[:2], device=neuro.device) >= self.probability
        return neuro * keep.unsqueeze(-1).to(dtype=neuro.dtype)


def time_shift_edge(neuro: torch.Tensor, shifts: torch.Tensor | int) -> torch.Tensor:
    """Shift each window along time by an integer number of samples, edge-replicated.

    A positive shift delays the signal (``out[t] = x[t - s]``); samples shifted
    in from outside the window repeat the edge value.  ``shifts`` is one int
    for the whole batch or a ``(batch,)`` integer tensor.  Shape is preserved.
    """
    if neuro.ndim != 3:
        raise ValueError(f"Expected EEG tensor shaped (batch, channels, time), got {tuple(neuro.shape)}")
    batch, channels, n_times = neuro.shape
    if isinstance(shifts, int):
        if shifts == 0:
            return neuro
        shifts = torch.full((batch,), shifts, device=neuro.device, dtype=torch.long)
    time_index = torch.arange(n_times, device=neuro.device)[None, :] - shifts.to(neuro.device)[:, None]
    time_index = time_index.clamp(0, n_times - 1)
    return neuro.gather(2, time_index[:, None, :].expand(batch, channels, n_times))


class TemporalShiftNoise(nn.Module):
    """Training-only augmentation: random integer time shift plus scaled Gaussian noise (NB-088).

    Each example gets its own shift drawn uniformly from ``[-max_shift,
    max_shift]`` samples (edge-replicated), then noise with standard deviation
    ``noise_std`` times that example's per-channel temporal standard deviation.
    ``BrainModule`` applies it only in training mode, before the stateless
    per-window normalization and the leading mask, so validation and inference
    are unchanged.  No parameters; nothing is checkpointed.
    """

    def __init__(self, max_shift: int, noise_std: float):
        super().__init__()
        if max_shift < 0 or noise_std < 0 or (max_shift == 0 and noise_std == 0):
            raise ValueError("TemporalShiftNoise needs max_shift >= 0, noise_std >= 0, and one of them positive")
        self.max_shift = max_shift
        self.noise_std = noise_std

    def forward(self, neuro: torch.Tensor) -> torch.Tensor:
        if self.max_shift:
            shifts = torch.randint(-self.max_shift, self.max_shift + 1, (neuro.shape[0],), device=neuro.device)
            neuro = time_shift_edge(neuro, shifts)
        if self.noise_std:
            scale = neuro.std(dim=-1, keepdim=True, unbiased=False)
            neuro = neuro + self.noise_std * scale * torch.randn_like(neuro)
        return neuro


class RepetitionAveragingDataset(torch.utils.data.Dataset):
    """Training-only repetition averaging (NB-092).

    Wraps a neuralset ``SegmentDataset``. Item *i* keeps its own segment and
    target. With probability ``average_prob`` its EEG is replaced by the mean of
    k windows of the same (participant, image): item *i* plus k-1 siblings drawn
    without replacement, k uniform over 2..min(max_repeats, group size). Each
    window is temporally standardized per channel first, so every repeat
    carries equal weight. The model's own per-window normalization and leading
    mask still run afterwards, exactly as for single trials. Validation and
    inference never see this wrapper.
    """

    def __init__(self, base, key: str, average_prob: float, max_repeats: int, seed: int):
        if not 0.0 < average_prob <= 1.0:
            raise ValueError("average_prob must be in (0, 1]")
        if max_repeats < 2:
            raise ValueError("max_repeats must be at least 2")
        self.base = base
        self.key = key
        self.average_prob = average_prob
        self.max_repeats = max_repeats
        self.generator = torch.Generator().manual_seed(seed)
        self.normalize = PerWindowChannelNormalize()
        groups: dict[tuple[str, str], list[int]] = {}
        for index, segment in enumerate(base.segments):
            trigger = segment.trigger
            groups.setdefault((str(trigger.extra["subject"]), str(trigger.filepath)), []).append(index)
        self.group_of: list[list[int]] = [[] for _ in range(len(base.segments))]
        for members in groups.values():
            for index in members:
                self.group_of[index] = members
        sizes = np.bincount([len(m) for m in groups.values()])
        self.group_size_counts = {int(size): int(count) for size, count in enumerate(sizes) if count}
        self.loads = 0
        self.items = 0
        self.averaged = 0

    def __len__(self) -> int:
        return len(self.base)

    def collate_fn(self, batches):
        return self.base.collate_fn(batches)

    def __getitem__(self, index: int):
        item = self.base[index]
        self.items += 1
        self.loads += 1
        members = self.group_of[index]
        upper = min(self.max_repeats, len(members))
        if upper < 2 or torch.rand((), generator=self.generator).item() >= self.average_prob:
            return item
        k = int(torch.randint(2, upper + 1, (), generator=self.generator).item())
        others = [m for m in members if m != index]
        order = torch.randperm(len(others), generator=self.generator)[: k - 1].tolist()
        if self.key not in item.data:
            raise KeyError(f"EEG key {self.key!r} not in item data {sorted(item.data)}")
        windows = [item.data[self.key].float()]
        for position in order:
            sibling = self.base[others[position]]
            windows.append(sibling.data[self.key].float())
        self.loads += len(order)
        self.averaged += 1
        stacked = torch.cat([self.normalize(w) for w in windows], dim=0)
        item.data[self.key] = stacked.mean(dim=0, keepdim=True).to(item.data[self.key].dtype)
        return item


class SoftGalleryTargetLoss(nn.Module):
    """KL from DINOv2 neighbour-soft labels to the prediction's gallery distribution (NB-088/NB-089).

    The gallery is the L2-normalized *training-image* targets, centered by
    their mean and re-normalized (the raw targets share a large common
    component: median raw cosine 0.68).  For a window with target ``t`` the
    soft label is ``softmax(c(t) . C / T)``; at ``T = 0.085`` the image itself
    keeps about 68% of the mass and the rest spreads over about 20 effective
    neighbours (calibrated 2026-11-10 on cell-5 training images).  The
    prediction's distribution is ``softmax(normalize(pred) . C / T)``.  Used as
    an auxiliary term next to the stock ClipLoss.  Buffers are not checkpointed.
    """

    def __init__(self, gallery: torch.Tensor, temperature: float):
        super().__init__()
        if temperature <= 0:
            raise ValueError("Soft-target temperature must be positive")
        unit = F.normalize(gallery.float(), dim=-1)
        self.register_buffer("mean", unit.mean(dim=0), persistent=False)
        self.register_buffer("centered", F.normalize(unit - unit.mean(dim=0), dim=-1), persistent=False)
        self.temperature = temperature

    def soft_labels(self, target: torch.Tensor) -> torch.Tensor:
        centered_target = F.normalize(F.normalize(target.float(), dim=-1) - self.mean, dim=-1)
        return F.softmax(centered_target @ self.centered.T / self.temperature, dim=-1)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            labels = self.soft_labels(target)
        log_p = F.log_softmax(F.normalize(prediction.float(), dim=-1) @ self.centered.T / self.temperature, dim=-1)
        return F.kl_div(log_p, labels, reduction="batchmean")


class CrossSubjectBatchSampler(torch.utils.data.Sampler):
    """NB-114: batches of ``images_per_batch`` images x ``k`` windows, the k windows
    of an image drawn from k different participants (one random window each).

    The epoch has the same number of batches as the stock shuffled loader
    (``len(dataset) // batch_size``). Images are visited in concatenated random
    permutations, so every eligible image appears equally often. Images seen by
    fewer than k training participants are left out (counted in the setup event).
    """

    def __init__(self, segments, batch_size: int, k: int, seed: int):
        if k < 2 or batch_size % k:
            raise ValueError("k must be >= 2 and divide the batch size")
        self.batch_size = batch_size
        self.k = k
        self.images_per_batch = batch_size // k
        self.seed = seed
        self.epoch = 0
        by_image: dict[str, dict[str, list[int]]] = {}
        for index, segment in enumerate(segments):
            trigger = segment.trigger
            by_image.setdefault(str(trigger.filepath), {}).setdefault(str(trigger.extra["subject"]), []).append(index)
        self.images = [subjects for _, subjects in sorted(by_image.items()) if len(subjects) >= k]
        self.n_images_total = len(by_image)
        self.n_images_excluded = len(by_image) - len(self.images)
        self.n_batches = len(segments) // batch_size
        if len(self.images) < self.images_per_batch:
            raise ValueError("Too few eligible images for one batch")

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order: list[int] = []
        needed = self.n_batches * self.images_per_batch
        # Whole batches per permutation (a random tail of < images_per_batch images is skipped
        # each pass) so no batch holds the same image twice.
        usable = (len(self.images) // self.images_per_batch) * self.images_per_batch
        while len(order) < needed:
            order.extend(rng.permutation(len(self.images))[:usable].tolist())
        for b in range(self.n_batches):
            batch: list[int] = []
            for image in order[b * self.images_per_batch:(b + 1) * self.images_per_batch]:
                subjects = list(self.images[image].values())
                for choice in rng.choice(len(subjects), size=self.k, replace=False):
                    windows = subjects[int(choice)]
                    batch.append(windows[int(rng.integers(len(windows)))])
            yield batch


class MultiPositiveInfoNCELoss(nn.Module):
    """Symmetric InfoNCE that keeps repeated fixed image targets positive.

    NeuralBench's stock ``ClipLoss`` has one diagonal positive per row.  A
    training batch can contain multiple EEG trials of the same image, whose
    frozen target embeddings are equal.  This objective assigns every such
    target as a positive for both retrieval directions rather than making the
    duplicate trials compete with one another.

    The target equality check is intentionally based on the retained frozen
    target vectors, never subject identity.  It is valid here because those
    vectors are the fixed representation of image identity used by retrieval.
    """

    def __init__(self, temperature: float, target_match_atol: float = 1e-6):
        super().__init__()
        if temperature <= 0:
            raise ValueError("InfoNCE temperature must be positive")
        if target_match_atol < 0:
            raise ValueError("Target-match tolerance must be non-negative")
        self.temperature = temperature
        self.target_match_atol = target_match_atol

    def _positive_mask(self, target: torch.Tensor) -> torch.Tensor:
        if target.ndim != 2:
            raise ValueError(
                "Multi-positive InfoNCE requires window-level (batch, embedding) targets, "
                f"got {tuple(target.shape)}"
            )
        # The diagonal is always positive. Equal frozen targets indicate
        # repeated presentations of the same image; the tolerance protects
        # against harmless float serialization differences.
        distances = (target[:, None, :] - target[None, :, :]).abs().amax(dim=-1)
        positives = distances <= self.target_match_atol
        if not positives.diagonal().all():
            raise RuntimeError("Every example must retain itself as a positive")
        return positives

    @staticmethod
    def _multi_positive_cross_entropy(scores: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
        log_probs = scores - torch.logsumexp(scores, dim=1, keepdim=True)
        positive_log_probs = log_probs.masked_fill(~positives, float("-inf"))
        return -torch.logsumexp(positive_log_probs, dim=1).mean()

    def forward(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        if estimate.ndim != 2 or candidate.ndim != 2:
            raise ValueError(
                "Multi-positive InfoNCE requires (batch, embedding) estimates and candidates"
            )
        if estimate.shape != candidate.shape:
            raise ValueError(
                "Multi-positive InfoNCE needs equally sized aligned estimate and candidate batches, "
                f"got {tuple(estimate.shape)} and {tuple(candidate.shape)}"
            )
        estimate = F.normalize(estimate, dim=-1)
        candidate = F.normalize(candidate, dim=-1)
        positives = self._positive_mask(candidate.detach())
        scores = estimate @ candidate.transpose(0, 1) / self.temperature
        return (
            self._multi_positive_cross_entropy(scores, positives)
            + self._multi_positive_cross_entropy(scores.transpose(0, 1), positives.transpose(0, 1))
        ) / 2


class GalleryInfoNCELoss(nn.Module):
    """InfoNCE whose negatives are *every* training image, not the batch.

    The stock ClipLoss classifies each EEG window among the 64 targets of its
    batch, so the model is never asked to rank an image against thousands of
    alternatives and is free to leave the shared mean component of the DINOv2
    space uncontrolled.  This objective scores each L2-normalized prediction
    against the fixed, L2-normalized embeddings of all training images and
    applies a cross-entropy over that whole gallery.  Repeated presentations of
    one image share a class, so duplicates in a batch are never negatives.

    The gallery is a non-persistent buffer: it is not written to checkpoints
    and the module has no parameters, so checkpoints keep the stock layout.
    """

    def __init__(self, gallery: torch.Tensor, temperature: float):
        super().__init__()
        if gallery.ndim != 2:
            raise ValueError("Gallery must be (n_images, embedding)")
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        self.register_buffer("gallery", F.normalize(gallery.float(), dim=-1), persistent=False)
        self.temperature = temperature

    def forward(self, estimate: torch.Tensor, image_index: torch.Tensor) -> torch.Tensor:
        if estimate.ndim != 2 or estimate.shape[1] != self.gallery.shape[1]:
            raise ValueError(f"Estimate shape {tuple(estimate.shape)} does not match gallery {tuple(self.gallery.shape)}")
        logits = F.normalize(estimate, dim=-1) @ self.gallery.transpose(0, 1) / self.temperature
        return F.cross_entropy(logits, image_index)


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


def _json_object(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON object: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("Model kwargs must be a JSON object")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(
    source: Path,
    split_seed: int = DEFAULT_SPLIT_SEED,
    exclude_validation_manifests: tuple[Path, ...] = (),
    final_training: bool = False,
) -> dict:
    """Construct a deterministic split, optionally excluding prior validation cells."""
    events = pd.read_parquet(source)
    images = events.loc[
        (events["type"] == "Image") & events["label"].isin(["stim_train", "stim_test"]),
        ["subject", "filepath", "label"],
    ].copy()
    subjects = np.asarray(sorted(images["subject"].dropna().unique()))
    if len(subjects) != 20:
        raise RuntimeError(f"Expected 20 Xu2025 participants, found {len(subjects)}")
    rng = np.random.default_rng(split_seed)
    shuffled_subjects = subjects.copy()
    rng.shuffle(shuffled_subjects)
    train_subjects = sorted(shuffled_subjects[:16].tolist())
    validation_subjects = sorted(shuffled_subjects[16:18].tolist())
    test_subjects = sorted(shuffled_subjects[18:].tolist())
    train_stimuli = np.asarray(sorted(images.loc[images.label == "stim_train", "filepath"].unique()))
    test_images = sorted(images.loc[images.label == "stim_test", "filepath"].unique().tolist())
    if len(train_stimuli) != 16540 or len(test_images) != 200:
        raise RuntimeError(f"Unexpected gallery sizes: train={len(train_stimuli)}, test={len(test_images)}")
    excluded_subjects: set[str] = set()
    excluded_images: set[str] = set()
    exclusion_provenance = []
    for path in exclude_validation_manifests:
        prior = json.loads(path.read_text(encoding="utf-8"))
        prior_split = prior["split"]
        excluded_subjects.update(prior_split["validation_subjects"])
        excluded_images.update(prior_split["validation_images"])
        exclusion_provenance.append({
            "path": str(path.resolve()),
            "sha256": _sha256(path),
        })
    if set(validation_subjects) & excluded_subjects:
        raise RuntimeError(
            "Generated validation participants overlap an excluded validation manifest; "
            "choose a different split seed"
        )
    eligible_validation_images = np.asarray(
        sorted(set(train_stimuli) - excluded_images)
    )
    if len(eligible_validation_images) < VALIDATION_GALLERY_SIZE:
        raise RuntimeError("Insufficient images after excluding prior validation galleries")
    validation_images = sorted(
        rng.choice(eligible_validation_images, size=VALIDATION_GALLERY_SIZE, replace=False).tolist()
    )
    validation_set = set(validation_images)
    train_images = sorted(set(train_stimuli) - validation_set)
    if final_training:
        # Final-model mode: the first would-be test participant joins training.
        # NeuralBench rejects an empty test partition, so the second stays as a
        # reserved, never-loaded test cell.  Validation is unchanged.
        train_subjects = sorted(train_subjects + test_subjects[:1])
        test_subjects = test_subjects[1:]

    assignments = {
        "train": images.subject.isin(train_subjects) & images.filepath.isin(train_images),
        "val": images.subject.isin(validation_subjects) & images.filepath.isin(validation_images),
        "test": images.subject.isin(test_subjects) & images.filepath.isin(test_images),
    }
    image_sets = {"train": set(train_images), "val": validation_set, "test": set(test_images)}
    subject_sets = {
        "train": set(train_subjects), "val": set(validation_subjects), "test": set(test_subjects),
    }
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if image_sets[first] & image_sets[second] or subject_sets[first] & subject_sets[second]:
            raise RuntimeError(f"{first}/{second} holdout overlap detected")
    return {
        "schema_version": 1,
        "purpose": "joint participant-and-image-held-out EEGNet transfer baseline",
        "final_training": final_training,
        "source_metadata": str(source.resolve()),
        "source_metadata_sha256": _sha256(source),
        "seed": split_seed,
        "excluded_prior_validation": exclusion_provenance,
        "split": {
            "train_subjects": train_subjects,
            "validation_subjects": validation_subjects,
            "test_subjects": test_subjects,
            "train_images": train_images,
            "validation_images": validation_images,
            "test_images": test_images,
        },
        "audit": {
            "expected_image_events": {name: int(mask.sum()) for name, mask in assignments.items()},
            "subjects": {name: len(values) for name, values in subject_sets.items()},
            "images": {name: len(values) for name, values in image_sets.items()},
            "overlap": {"participants": 0, "images": 0},
            "discarded_image_events": int(len(images) - sum(mask.sum() for mask in assignments.values())),
        },
    }


def _init_channel_names(checkpoint: Path) -> list[str] | None:
    """Input channel order recorded by the run that produced ``checkpoint``."""
    for root in (checkpoint.parent.parent.parent, checkpoint.parent.parent.parent.parent):
        events = root / "events.jsonl"
        if events.is_file():
            for line in events.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("event") == "input_channels":
                    return list(record["names"])
    return None


def load_init_checkpoint(path: Path) -> dict:
    """Read model weights (and recorded channel order) for ``--init-checkpoint``."""
    if not path.is_file():
        raise FileNotFoundError(f"Init checkpoint does not exist: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    model_state = {
        key.removeprefix("model."): value
        for key, value in state.get("state_dict", {}).items() if key.startswith("model.")
    }
    if not model_state:
        raise RuntimeError(f"Init checkpoint has no model.* weights: {path}")
    channels = _init_channel_names(path)
    if channels is None:
        raise RuntimeError(
            "Init checkpoint's run did not record its input channel order (events.jsonl 'input_channels'); "
            "refusing to transfer spatial filters blindly"
        )
    return {"path": str(path), "sha256": _sha256(path), "epoch": state.get("epoch"),
            "global_step": state.get("global_step"), "model_state": model_state, "channels": channels}


def apply_init_checkpoint(model: nn.Module, init: dict, channels: list[str]) -> None:
    """Strictly load ``init`` into ``model`` after checking the channel order matches."""
    if list(channels) != list(init["channels"]):
        raise RuntimeError(
            "Input channel order differs between the init checkpoint and this run: "
            f"init={init['channels']} this={list(channels)}"
        )
    own = model.state_dict()
    mismatched = [k for k, v in init["model_state"].items() if k in own and own[k].shape != v.shape]
    if mismatched:
        raise RuntimeError(f"Init checkpoint tensor shapes differ: {mismatched[:5]}")
    model.load_state_dict(init["model_state"], strict=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh artifact directory")
    parser.add_argument("--source-config", type=Path,
                        help="Verified base NeuralBench config for an EEGNet strict run")
    parser.add_argument("--resume", type=Path,
                        help="Resume a retained full-state last.ckpt in its existing artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Build and audit the split; do not train")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs for this predeclared launcher")
    parser.add_argument("--model-seed", type=int, default=33, help="Model initialization seed")
    parser.add_argument("--brain-model-name", default="EEGNet",
                        help="Registered NeuralBench brain model name (default: EEGNet)")
    parser.add_argument("--brain-model-kwargs", type=_json_object, default={},
                        help="JSON object of registered brain-model constructor kwargs")
    parser.add_argument("--model-preset", choices=("bendr",),
                        help="Use a registered pretrained-model preset instead of the EEGNet base config")
    parser.add_argument("--downstream-wrapper", default="linear_probe_mean",
                        help="Registered adaptation preset used with --model-preset")
    parser.add_argument("--limit-train-batches", type=int,
                        help="Bound training batches per epoch for a technical diagnostic")
    parser.add_argument("--limit-val-batches", type=int,
                        help="Bound validation batches per epoch for a technical diagnostic")
    parser.add_argument("--optimizer-lr", type=float,
                        help="Override AdamW learning rate (and preserve the model preset otherwise)")
    parser.add_argument("--scheduler-max-lr", type=float,
                        help="Override OneCycle maximum learning rate (and preserve the model preset otherwise)")
    parser.add_argument("--abort-on-nonfinite", action="store_true",
                        help="Raise immediately on a non-finite training loss instead of wasting patience epochs")
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED,
                        help="Seed used only to construct the participant/image manifest")
    parser.add_argument("--data-seed", type=int, default=DEFAULT_DATA_SEED,
                        help="DataLoader shuffle/order seed; separate from the split seed")
    parser.add_argument("--channel-dropout-p", type=float, default=0.0,
                        help="Whole-channel mask probability applied during training only")
    parser.add_argument("--pre-stimulus-mask-samples", type=int, default=0,
                        help="Leading preprocessed EEG samples set to zero in every forward pass")
    parser.add_argument("--per-window-channel-normalize", action="store_true",
                        help="Stateless per-window/per-channel standardization in every forward pass")
    parser.add_argument("--expected-time-samples", type=int, default=EXPECTED_TIME_SAMPLES,
                        help="Expected input time-axis length; 120 for EEGNet, 256 for BENDR")
    parser.add_argument("--subject-adversary-strength", type=float, default=0.0,
                        help="Gradient-reversal strength for source-participant invariance; zero disables it")
    parser.add_argument("--subject-adversary-hidden-width", type=int, default=128,
                        help="Hidden width of the source-participant adversary")
    parser.add_argument("--objective", choices=("clip-single-positive", "multi-positive-infonce", "gallery-infonce"),
                        default="clip-single-positive",
                        help="Training objective; multi-positive groups duplicate targets; gallery-infonce uses every training image as a negative")
    parser.add_argument("--gallery-targets", type=Path,
                        help="NPZ with 'gallery' (n, 1536) DINOv2 targets and 'gallery_paths'; required for --objective gallery-infonce")
    parser.add_argument("--gallery-temperature", type=float, default=0.07,
                        help="Fixed softmax temperature for --objective gallery-infonce")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early-stopping patience in epochs on the batch-rank proxy (default 10)")
    parser.add_argument("--batch-size", type=int,
                        help="Override the training batch size (the 10 window-hour epoch cap still applies)")
    parser.add_argument("--contrastive-temperature", type=float, default=0.07,
                        help="Fixed temperature for --objective multi-positive-infonce")
    parser.add_argument("--distill-teacher-checkpoint", type=Path,
                        help="Frozen same-contract teacher checkpoint; enables training-only self-distillation")
    parser.add_argument("--distill-weight", type=float, default=0.25,
                        help="Multiplier for the teacher/student batch-similarity KL term")
    parser.add_argument("--distill-temperature", type=float, default=0.07,
                        help="Temperature for teacher/student batch-similarity distributions")
    parser.add_argument("--augment-max-shift", type=int, default=0,
                        help="Training-only random time shift, uniform in [-N, N] samples (edge-replicated); 0 disables")
    parser.add_argument("--augment-noise-std", type=float, default=0.0,
                        help="Training-only Gaussian noise, as a fraction of each example's per-channel std; 0 disables")
    parser.add_argument("--soft-target-weight", type=float, default=0.0,
                        help="Weight of the auxiliary DINOv2 neighbour-soft-label KL term (needs --gallery-targets); 0 disables")
    parser.add_argument("--soft-target-temperature", type=float, default=0.085,
                        help="Temperature of the soft labels and of the prediction's gallery distribution")
    parser.add_argument("--regression-weight", type=float, default=0.0,
                        help="Weight of an auxiliary centered-cosine regression term, 1 - cos(pred, normalize(target) - "
                             "mean training target) (needs --gallery-targets); 0 disables")
    parser.add_argument("--concept-blend-alpha", type=float, default=0.0,
                        help="NB-111: train against normalize((1-a)*target + a*mean of its THINGS concept's training-split "
                             "targets) under the stock ClipLoss (needs --gallery-targets and --concept-metadata); 0 disables")
    parser.add_argument("--concept-metadata", type=Path,
                        help="Gifford2022 image_metadata.npy (train_img_concepts in Xu2025 stimulus index order)")
    parser.add_argument("--cross-subject-k", type=int, default=0,
                        help="NB-114: training batches of batch_size/k images x k windows from k different "
                             "participants; the stock-scored image loss counts each image once; 0 disables")
    parser.add_argument("--consistency-weight", type=float, default=0.0,
                        help="NB-114: weight of the cross-participant term (each window's prediction retrieves the "
                             "other participants' predictions of the same image among the batch); needs --cross-subject-k")
    parser.add_argument("--aux-targets", type=Path,
                        help="NB-113: NPZ (gallery, gallery_paths) of auxiliary targets (e.g. a shallower DINOv2 layer) for a "
                             "training-only linear head on the features entering the network's final layer")
    parser.add_argument("--aux-weight", type=float, default=0.0,
                        help="NB-113: weight of the auxiliary head's stock-ClipLoss term; 0 disables")
    parser.add_argument("--alt-targets", type=Path,
                        help="NB-112: NPZ (gallery, gallery_paths) of alternative training targets, e.g. DINOv2 of blurred images")
    parser.add_argument("--alt-target-prob", type=float, default=0.0,
                        help="NB-112: per training window, probability of training against its --alt-targets row instead of its own target")
    parser.add_argument("--repeat-average-prob", type=float, default=0.0,
                        help="NB-092: probability that a training example is the mean of k>=2 repeats of its (participant, image); 0 disables")
    parser.add_argument("--repeat-average-max", type=int, default=8,
                        help="NB-092: largest k for repetition averaging (capped by the group size)")
    parser.add_argument("--manifest-reference", type=Path,
                        help="Existing manifest that must exactly match the generated split")
    parser.add_argument("--exclude-validation-manifest", type=Path, action="append", default=[],
                        help="Prior manifest whose validation participants and images are excluded")
    parser.add_argument("--must-differ-from-manifest", type=Path,
                        help="Existing manifest whose validation people and images must differ")
    parser.add_argument("--manifest-file", type=Path,
                        help="Use this precomputed split manifest (e.g. a non-Xu2025 pretraining study) instead of building the Xu2025 split")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Initialize the brain model from this checkpoint's model.* weights (strict, same input channels) before training")
    parser.add_argument("--final-all-participants", action="store_true",
                        help="Final-model mode: train on 19 participants (one would-be test participant joins "
                             "training); validation cell unchanged, one test participant stays reserved")
    parser.add_argument("--experiment-id", default="NB-017", help=argparse.SUPPRESS)
    parser.add_argument("--design-baseline", default="NB-017 joint-holdout baseline",
                        help=argparse.SUPPRESS)
    parser.add_argument("--changed-factor", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.limit_train_batches is not None and args.limit_train_batches < 1:
        raise ValueError("--limit-train-batches must be positive when provided")
    if args.limit_val_batches is not None and args.limit_val_batches < 1:
        raise ValueError("--limit-val-batches must be positive when provided")
    if args.optimizer_lr is not None and args.optimizer_lr <= 0:
        raise ValueError("--optimizer-lr must be positive when provided")
    if args.scheduler_max_lr is not None and args.scheduler_max_lr <= 0:
        raise ValueError("--scheduler-max-lr must be positive when provided")
    if args.distill_weight < 0:
        raise ValueError("--distill-weight must be non-negative")
    if args.distill_temperature <= 0:
        raise ValueError("--distill-temperature must be positive")
    if args.distill_teacher_checkpoint is not None:
        args.distill_teacher_checkpoint = args.distill_teacher_checkpoint.resolve()
        if not args.distill_teacher_checkpoint.is_file():
            raise FileNotFoundError(f"Teacher checkpoint not found: {args.distill_teacher_checkpoint}")
    if args.distill_teacher_checkpoint is not None and args.subject_adversary_strength:
        raise ValueError("Combine self-distillation and source-subject adversary only in a separately predeclared run")
    if args.source_config is not None:
        args.source_config = args.source_config.resolve()
        if not args.source_config.is_file():
            raise FileNotFoundError(f"Source config does not exist: {args.source_config}")
    if not 0.0 <= args.channel_dropout_p < 1.0:
        raise ValueError("--channel-dropout-p must be in [0, 1)")
    if args.augment_max_shift < 0 or args.augment_noise_std < 0:
        raise ValueError("--augment-max-shift and --augment-noise-std must be non-negative")
    augment = bool(args.augment_max_shift or args.augment_noise_std)
    if augment and args.channel_dropout_p:
        raise ValueError("Combine time-shift/noise augmentation and channel dropout only in a separately predeclared run")
    if args.soft_target_weight < 0 or args.soft_target_temperature <= 0:
        raise ValueError("--soft-target-weight must be non-negative and --soft-target-temperature positive")
    if args.soft_target_weight and (
        args.objective != "clip-single-positive" or args.distill_teacher_checkpoint is not None or args.subject_adversary_strength
    ):
        raise ValueError("--soft-target-weight is an auxiliary to the stock ClipLoss only; do not combine it with "
                         "another objective, distillation or the subject adversary")
    if args.soft_target_weight and args.gallery_targets is None:
        raise ValueError("--soft-target-weight requires --gallery-targets")
    if args.regression_weight < 0:
        raise ValueError("--regression-weight must be non-negative")
    if args.regression_weight and (
        args.objective != "clip-single-positive" or args.distill_teacher_checkpoint is not None
        or args.subject_adversary_strength or args.soft_target_weight
    ):
        raise ValueError("--regression-weight is an auxiliary to the stock ClipLoss only; do not combine it with "
                         "another objective, distillation, soft targets or the subject adversary")
    if args.regression_weight and args.gallery_targets is None:
        raise ValueError("--regression-weight requires --gallery-targets")
    if not 0.0 <= args.concept_blend_alpha <= 1.0:
        raise ValueError("--concept-blend-alpha must be in [0, 1]")
    if args.concept_blend_alpha and (
        args.objective != "clip-single-positive" or args.distill_teacher_checkpoint is not None
        or args.subject_adversary_strength or args.soft_target_weight or args.regression_weight
    ):
        raise ValueError("--concept-blend-alpha replaces the stock ClipLoss targets only; do not combine it with "
                         "another objective, distillation, soft targets, regression or the subject adversary")
    if args.cross_subject_k and (
        args.cross_subject_k < 2 or args.aux_weight or args.alt_target_prob or args.concept_blend_alpha
        or args.repeat_average_prob or args.objective != "clip-single-positive"
        or args.distill_teacher_checkpoint is not None or args.subject_adversary_strength
        or args.soft_target_weight or args.regression_weight
    ):
        raise ValueError("--cross-subject-k needs k >= 2 with the stock ClipLoss and no other target/loss/loader changes")
    if args.consistency_weight < 0 or (args.consistency_weight and not args.cross_subject_k):
        raise ValueError("--consistency-weight must be non-negative and needs --cross-subject-k")
    if args.aux_weight < 0:
        raise ValueError("--aux-weight must be non-negative")
    if args.aux_weight and (
        args.aux_targets is None or args.gallery_targets is None or args.alt_target_prob or args.concept_blend_alpha
        or args.objective != "clip-single-positive" or args.distill_teacher_checkpoint is not None
        or args.subject_adversary_strength or args.soft_target_weight or args.regression_weight
    ):
        raise ValueError("--aux-weight needs --aux-targets and --gallery-targets, with the stock ClipLoss and no other target/loss changes")
    if not 0.0 <= args.alt_target_prob <= 1.0:
        raise ValueError("--alt-target-prob must be in [0, 1]")
    if args.alt_target_prob and (
        args.alt_targets is None or args.gallery_targets is None or args.concept_blend_alpha
        or args.objective != "clip-single-positive" or args.distill_teacher_checkpoint is not None
        or args.subject_adversary_strength or args.soft_target_weight or args.regression_weight
    ):
        raise ValueError("--alt-target-prob needs --alt-targets and --gallery-targets, with the stock ClipLoss and no other target/loss changes")
    if args.concept_blend_alpha and (args.gallery_targets is None or args.concept_metadata is None):
        raise ValueError("--concept-blend-alpha requires --gallery-targets and --concept-metadata")
    if not 0.0 <= args.repeat_average_prob <= 1.0 or args.repeat_average_max < 2:
        raise ValueError("--repeat-average-prob must be in [0, 1] and --repeat-average-max at least 2")
    if args.repeat_average_prob and (augment or args.channel_dropout_p or args.soft_target_weight):
        raise ValueError("Combine repetition averaging with augmentation, channel dropout or soft targets only in a separately predeclared run")
    if args.expected_time_samples < 2:
        raise ValueError("--expected-time-samples must be at least 2")
    if not 0 <= args.pre_stimulus_mask_samples < args.expected_time_samples:
        raise ValueError(
            f"--pre-stimulus-mask-samples must be in [0, {args.expected_time_samples})"
        )
    if not 0.0 <= args.subject_adversary_strength <= 1.0:
        raise ValueError("--subject-adversary-strength must be in [0, 1]")
    if args.subject_adversary_strength and args.subject_adversary_hidden_width < 1:
        raise ValueError("--subject-adversary-hidden-width must be positive when enabled")
    if args.contrastive_temperature <= 0:
        raise ValueError("--contrastive-temperature must be positive")
    if args.gallery_temperature <= 0:
        raise ValueError("--gallery-temperature must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    gallery_data = None
    if (args.objective == "gallery-infonce" or args.soft_target_weight or args.regression_weight or args.concept_blend_alpha
            or args.alt_target_prob or args.aux_weight):
        if args.gallery_targets is None:
            raise ValueError("--objective gallery-infonce and --soft-target-weight require --gallery-targets")
        args.gallery_targets = args.gallery_targets.resolve()
        if not args.gallery_targets.is_file():
            raise FileNotFoundError(f"Gallery targets not found: {args.gallery_targets}")
        gallery_data = np.load(args.gallery_targets, allow_pickle=False)
        if gallery_data["gallery"].shape[1] != 1536 or len(gallery_data["gallery_paths"]) != len(gallery_data["gallery"]):
            raise ValueError("Gallery NPZ must hold (n, 1536) targets aligned with gallery_paths")
    resume_root = None
    resume_state = None
    if args.resume is not None:
        args.resume = args.resume.resolve()
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {args.resume}")
        # Strict launchers keep checkpoints under <artifact>/runs/<uid>/.
        resume_root = args.resume.parent.parent.parent
        required = (resume_root / "split-manifest.json", resume_root / "design.json")
        if not all(path.is_file() for path in required):
            raise RuntimeError("--resume checkpoint is not in a recognized strict-run artifact root")
        if args.output is None:
            args.output = resume_root
        elif args.output.resolve() != resume_root:
            raise RuntimeError("--resume may only write into the checkpoint's existing artifact directory")
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        missing = {"epoch", "global_step", "optimizer_states", "lr_schedulers"}.difference(resume_state)
        if missing:
            raise RuntimeError(f"Resume checkpoint lacks full trainer state: {sorted(missing)}")
    repo = Path(__file__).resolve().parents[1]
    source = repo.parent / "cache/name=Xu2025Alljoined-b7782d64/cache/data/__exca_no_input__-3a94afcb.parquet"
    if not source.is_file():
        raise FileNotFoundError(f"Cached Xu2025 metadata not found: {source}")
    exclusion_manifests = tuple(path.resolve() for path in args.exclude_validation_manifest)
    for path in exclusion_manifests:
        if not path.is_file():
            raise FileNotFoundError(f"Excluded validation manifest does not exist: {path}")
    if args.manifest_file is not None:
        if exclusion_manifests or args.final_all_participants:
            raise ValueError("--manifest-file cannot be combined with --exclude-validation-manifest or --final-all-participants")
        args.manifest_file = args.manifest_file.resolve()
        manifest = json.loads(args.manifest_file.read_text(encoding="utf-8"))
        if not {"split", "audit"} <= set(manifest):
            raise RuntimeError("--manifest-file must contain 'split' and 'audit' sections")
    else:
        manifest = build_manifest(
            source,
            split_seed=args.split_seed,
            exclude_validation_manifests=exclusion_manifests,
            final_training=args.final_all_participants,
        )
    init_state = None
    if args.init_checkpoint is not None:
        args.init_checkpoint = args.init_checkpoint.resolve()
        init_state = load_init_checkpoint(args.init_checkpoint)
    manifest_reference = args.manifest_reference.resolve() if args.manifest_reference else None
    if manifest_reference is not None:
        if not manifest_reference.is_file():
            raise FileNotFoundError(f"Manifest reference does not exist: {manifest_reference}")
        expected_manifest = json.loads(manifest_reference.read_text(encoding="utf-8"))
        if manifest["split"] != expected_manifest["split"]:
            raise RuntimeError("Generated split does not exactly match --manifest-reference")
    different_manifest = (
        args.must_differ_from_manifest.resolve() if args.must_differ_from_manifest else None
    )
    if different_manifest is not None:
        if not different_manifest.is_file():
            raise FileNotFoundError(f"Comparison manifest does not exist: {different_manifest}")
        prior_manifest = json.loads(different_manifest.read_text(encoding="utf-8"))
        prior_split = prior_manifest["split"]
        split = manifest["split"]
        if split["validation_subjects"] == prior_split["validation_subjects"]:
            raise RuntimeError("New split reuses the prior validation participants")
        if split["validation_images"] == prior_split["validation_images"]:
            raise RuntimeError("New split reuses the prior validation image gallery")
    if resume_root is not None:
        recorded_manifest = json.loads((resume_root / "split-manifest.json").read_text(encoding="utf-8"))
        if manifest != recorded_manifest:
            raise RuntimeError("Generated split does not match the existing resume artifact manifest")
    if args.pre_stimulus_mask_samples:
        probe = torch.ones(1, 32, args.expected_time_samples)
        masked_probe = PreStimulusZeroMask(
            args.pre_stimulus_mask_samples, args.expected_time_samples
        )(probe)
        if not (
            torch.count_nonzero(masked_probe[..., : args.pre_stimulus_mask_samples]) == 0
            and torch.equal(masked_probe[..., args.pre_stimulus_mask_samples :], probe[..., args.pre_stimulus_mask_samples :])
        ):
            raise RuntimeError("Pre-stimulus zero-mask preflight failed")
    if args.per_window_channel_normalize:
        probe = torch.tensor([[[2.0, 4.0, 6.0], [5.0, 5.0, 5.0]]])
        normalized = PerWindowChannelNormalize()(probe)
        if not torch.isfinite(normalized).all() or not torch.allclose(
            normalized[0, 0].mean(), torch.tensor(0.0), atol=1e-6
        ):
            raise RuntimeError("Per-window channel normalization preflight failed")
    if args.objective == "multi-positive-infonce":
        # Verify the duplicate-target branch with a small deterministic batch
        # before creating any external artifact or starting training.
        objective_probe = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        objective_loss = MultiPositiveInfoNCELoss(args.contrastive_temperature)(
            objective_probe, objective_probe
        )
        if not torch.isfinite(objective_loss):
            raise RuntimeError("Multi-positive InfoNCE preflight produced a non-finite loss")
    gallery_rows = None
    if gallery_data is not None:
        path_to_row = {path: row for row, path in enumerate(gallery_data["gallery_paths"].tolist())}
        missing_paths = [path for path in manifest["split"]["train_images"] if path not in path_to_row]
        if missing_paths:
            raise RuntimeError(f"{len(missing_paths)} training images are missing from the gallery NPZ, e.g. {missing_paths[:3]}")
        gallery_rows = np.asarray([path_to_row[path] for path in manifest["split"]["train_images"]])
        probe_loss = GalleryInfoNCELoss(torch.eye(3), args.gallery_temperature)(torch.eye(3), torch.arange(3))
        if not torch.isfinite(probe_loss):
            raise RuntimeError("Gallery InfoNCE preflight produced a non-finite loss")
    if args.check_only:
        preset_contract = None
        if args.model_preset is not None:
            # Validate the registered preset and expose its declared input
            # contract without creating an artifact or downloading weights.
            _install_windows_resource_shim()
            from neuralbench.experiment_config import build_experiment_configs
            from neuralbench.main import Experiment

            candidates = build_experiment_configs(
                "eeg", "image", model=args.model_preset, dataset="xu2025alljoined",
                downstream_wrapper=args.downstream_wrapper, retry=True,
            )
            matching = [candidate for candidate in candidates if candidate.get("seed") == args.model_seed]
            if len(matching) != 1:
                raise RuntimeError(
                    f"Expected exactly one {args.model_preset} preset for model seed {args.model_seed}, "
                    f"found {len(matching)}"
                )
            preset = matching[0]
            preset_contract = {
                "frequency_hz": preset.get("data.neuro.frequency"),
                "start_s": preset.get("data.start"),
                "duration_s": preset.get("data.duration"),
                "brain_model_config": preset.get("brain_model_config"),
                "channel_adapter_config": preset.get("downstream_model_wrapper.channel_adapter_config"),
            }
            frequency = preset_contract["frequency_hz"]
            duration = preset_contract["duration_s"]
            if frequency != 256.0 or duration != 1.0:
                raise RuntimeError(
                    f"Unexpected {args.model_preset} compatibility contract: "
                    f"frequency={frequency}, duration={duration}"
                )
            if args.expected_time_samples != int(frequency * duration):
                raise RuntimeError(
                    f"Expected {args.expected_time_samples} samples but the {args.model_preset} "
                    f"contract resolves to {int(frequency * duration)}"
                )
            # Validate the same key overrides used by the actual run. This
            # exercises NeuralBench's config discriminator without touching
            # the cache, downloading weights, or creating an artifact.
            preset["infra.folder"] = str(repo.parent / "results" / args.experiment_id / "_preflight_")
            preset["infra.cluster"] = None
            preset["data.neuro.infra.cluster"] = None
            preset["data.target.infra.cluster"] = None
            preset["data.seed"] = args.data_seed
            preset["data.num_workers"] = 0
            preset["data.prefetch_factor"] = None
            preset["data.persistent_workers"] = False
            preset["data"]["study"]["split"] = JointParticipantImageHoldout(
                manifest_path=repo.parent / "results" / args.experiment_id / "_preflight_" / "split-manifest.json"
            )
            preset["trainer_config.n_epochs"] = args.epochs
            preset["trainer_config.limit_train_batches"] = args.limit_train_batches
            preset["trainer_config.limit_val_batches"] = args.limit_val_batches
            if args.optimizer_lr is not None:
                preset["lightning_optimizer_config.optimizer.lr"] = args.optimizer_lr
            if args.scheduler_max_lr is not None:
                preset["lightning_optimizer_config.scheduler.kwargs.max_lr"] = args.scheduler_max_lr
            preset["max_neuro_hours_per_epoch"] = 10
            preset["validate_before_training"] = True
            preset["delete_checkpoints_on_exit"] = False
            Experiment(**preset)
        print(json.dumps(manifest["audit"], indent=2))
        print(json.dumps({
            "brain_model_name": args.model_preset or args.brain_model_name,
            "brain_model_kwargs": args.brain_model_kwargs if args.model_preset is None else "preset-defined",
            "model_preset": args.model_preset,
            "downstream_wrapper": args.downstream_wrapper if args.model_preset else None,
            "limit_train_batches": args.limit_train_batches,
            "limit_val_batches": args.limit_val_batches,
            "optimizer_lr_override": args.optimizer_lr,
            "scheduler_max_lr_override": args.scheduler_max_lr,
            "abort_on_nonfinite": args.abort_on_nonfinite,
            "distillation": None if args.distill_teacher_checkpoint is None else {
                "teacher_checkpoint": str(args.distill_teacher_checkpoint),
                "teacher_sha256": _sha256(args.distill_teacher_checkpoint),
                "weight": args.distill_weight,
                "temperature": args.distill_temperature,
                "policy": "training-only frozen teacher; strict model-state load is verified before fit",
            },
        }, indent=2))
        if preset_contract is not None:
            print(json.dumps({"preset_declared_input_contract": preset_contract}, indent=2, default=str))
        if args.pre_stimulus_mask_samples:
            print(json.dumps({
                "pre_stimulus_mask_samples": args.pre_stimulus_mask_samples,
                "expected_time_samples": args.expected_time_samples,
                "masked_interval_s": [-0.2, 0.0],
                "policy": "post-preprocessing; train, validation, and retrieval; shape preserved",
            }, indent=2))
        if args.per_window_channel_normalize:
            print(json.dumps({
                "per_window_channel_normalize": True,
                "std_floor": 1e-4,
                "policy": "stateless per-window/per-channel temporal standardization after preprocessing, before the fixed leading mask",
            }, indent=2))
        if args.subject_adversary_strength:
            print(json.dumps({
                "source_subject_adversary": {
                    "strength": args.subject_adversary_strength,
                    "hidden_width": args.subject_adversary_hidden_width,
                    "n_source_subjects": 16,
                    "label_policy": "training source subject_id only; no validation or inference identity input",
                }
            }, indent=2))
        if args.objective == "multi-positive-infonce":
            print(json.dumps({
                "objective": args.objective,
                "temperature": args.contrastive_temperature,
                "normalization": "L2-normalize both predictions and fixed targets",
                "positive_policy": "all retained fixed targets equal within atol=1e-6 are positives",
                "directions": "symmetric EEG-to-image and image-to-EEG",
            }, indent=2))
        if args.objective == "gallery-infonce":
            print(json.dumps({
                "objective": args.objective,
                "temperature": args.gallery_temperature,
                "gallery_targets": str(args.gallery_targets),
                "gallery_targets_sha256": _sha256(args.gallery_targets),
                "n_gallery_classes": int(len(gallery_rows)),
                "batch_size": args.batch_size,
            }, indent=2))
        if init_state is not None:
            print(json.dumps({"init_checkpoint": {k: init_state[k] for k in ("path", "sha256", "epoch", "global_step")},
                              "init_channels": init_state["channels"],
                              "n_init_tensors": len(init_state["model_state"])}, indent=2))
        if resume_state is not None:
            print(
                f"Resume checkpoint valid: epoch {resume_state['epoch']}, "
                f"step {resume_state['global_step']}."
            )
        print(f"{args.experiment_id} split preflight passed; no training started.")
        return
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = repo.parent / "results" / args.experiment_id / stamp
    args.output = args.output.resolve()
    if resume_root is None and args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")
    if resume_root is None:
        args.output.mkdir(parents=True)
        (args.output / "split-manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    log = (args.output / "training.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = TeeStream(sys.stdout, log), TeeStream(sys.stderr, log)
    print(f"{args.experiment_id} artifacts: {args.output}", flush=True)

    _install_windows_resource_shim()
    import yaml
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from neuralbench.experiment_config import build_experiment_configs
    from neuralbench.main import Experiment

    if args.model_preset is None:
        legacy_config = next(
            (repo.parent / "results/neuralbench.main.Experiment.run,1").glob("*be64beec/config.yaml"),
            None,
        )
        source_config = args.source_config or legacy_config
        if source_config is None:
            raise RuntimeError(
                "No base EEGNet config was found. Pass --source-config <audited-config.yaml>."
            )
        config = yaml.safe_load(source_config.read_text())
        config["infra"]["folder"] = str(args.output / "runs")
        config["infra"]["mode"] = "retry"
        config["infra"]["cluster"] = None
        config["seed"] = args.model_seed
        config["brain_model_config"] = {
            "name": args.brain_model_name,
            "kwargs": args.brain_model_kwargs,
        }
        config["data"]["seed"] = args.data_seed
        if args.batch_size is not None:
            config["data"]["batch_size"] = args.batch_size
        config["data"]["num_workers"] = 0
        config["data"]["prefetch_factor"] = None
        config["data"]["persistent_workers"] = False
        config["data"]["study"]["steps"]["split"] = JointParticipantImageHoldout(
            manifest_path=args.output / "split-manifest.json"
        )
        config["trainer_config"]["n_epochs"] = args.epochs
        config["trainer_config"]["patience"] = args.patience
        config["trainer_config"]["enable_progress_bar"] = True
        config["trainer_config"]["log_every_n_steps"] = 20
        if args.limit_train_batches is not None:
            config["trainer_config"]["limit_train_batches"] = args.limit_train_batches
        if args.limit_val_batches is not None:
            config["trainer_config"]["limit_val_batches"] = args.limit_val_batches
        if args.optimizer_lr is not None:
            config["lightning_optimizer_config"]["optimizer"]["lr"] = args.optimizer_lr
        if args.scheduler_max_lr is not None:
            config["lightning_optimizer_config"]["scheduler"]["kwargs"]["max_lr"] = args.scheduler_max_lr
        config["max_neuro_hours_per_epoch"] = 10
        config["validate_before_training"] = True
        config["delete_checkpoints_on_exit"] = False
        config["wandb_config"] = None
        config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}
    else:
        candidates = build_experiment_configs(
            "eeg", "image", model=args.model_preset, dataset="xu2025alljoined",
            downstream_wrapper=args.downstream_wrapper, retry=True,
        )
        matching = [candidate for candidate in candidates if candidate.get("seed") == args.model_seed]
        if len(matching) != 1:
            raise RuntimeError(
                f"Expected exactly one {args.model_preset} preset for model seed {args.model_seed}, "
                f"found {len(matching)}"
            )
        config = matching[0]
        config["infra.folder"] = str(args.output / "runs")
        config["infra.cluster"] = None
        config["infra.mode"] = "retry"
        config["data.neuro.infra.cluster"] = None
        config["data.target.infra.cluster"] = None
        config["seed"] = args.model_seed
        config["data.seed"] = args.data_seed
        config["data.num_workers"] = 0
        config["data.prefetch_factor"] = None
        config["data.persistent_workers"] = False
        config["data"]["study"]["split"] = JointParticipantImageHoldout(
            manifest_path=args.output / "split-manifest.json"
        )
        config["trainer_config.n_epochs"] = args.epochs
        config["trainer_config.patience"] = args.patience
        config["trainer_config.enable_progress_bar"] = True
        config["trainer_config.log_every_n_steps"] = 20
        config["trainer_config.limit_train_batches"] = args.limit_train_batches
        config["trainer_config.limit_val_batches"] = args.limit_val_batches
        if args.optimizer_lr is not None:
            config["lightning_optimizer_config.optimizer.lr"] = args.optimizer_lr
        if args.scheduler_max_lr is not None:
            config["lightning_optimizer_config.scheduler.kwargs.max_lr"] = args.scheduler_max_lr
        config["max_neuro_hours_per_epoch"] = 10
        config["validate_before_training"] = True
        config["delete_checkpoints_on_exit"] = False
        config["wandb_config"] = None
        config["csv_config"] = {"name": "curves", "version": 0, "flush_logs_every_n_steps": 1}

    experiment = Experiment(**config)
    identity = json.dumps(experiment.model_dump(mode="json"), sort_keys=True)
    experiment.infra._uid_string = "{method:.0}{version:.0}{uid:.0}" + args.experiment_id.lower() + "-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    if resume_root is None:
        (args.output / "resolved-config.yaml").write_text(
            yaml.safe_dump(experiment.model_dump(mode="json")), encoding="utf-8"
        )
        (args.output / "design.json").write_text(json.dumps({
        "baseline": args.design_baseline,
        "changed_factor": (
            args.changed_factor
            if args.changed_factor is not None else (
                "post-preprocessing leading-sample zero mask on every forward pass"
                if args.pre_stimulus_mask_samples
                else (
                    "stateless per-window channel normalization after preprocessing"
                    if args.per_window_channel_normalize
                    else (
                    "training-only whole-channel dropout after preprocessing"
                    if args.channel_dropout_p
                    else f"brain model={args.model_preset or args.brain_model_name}"
                    )
                )
            )
        ),
        "training": {
            "epochs": args.epochs,
            "patience": args.patience,
            "max_neuro_hours_per_epoch": 10,
            "brain_model_name": args.model_preset or args.brain_model_name,
            "brain_model_kwargs": args.brain_model_kwargs if args.model_preset is None else "preset-defined",
            "model_preset": args.model_preset,
            "downstream_wrapper": args.downstream_wrapper if args.model_preset else None,
            "limit_train_batches": args.limit_train_batches,
            "limit_val_batches": args.limit_val_batches,
            "optimizer_lr_override": args.optimizer_lr,
            "scheduler_max_lr_override": args.scheduler_max_lr,
            "abort_on_nonfinite": args.abort_on_nonfinite,
            "model_seed": args.model_seed,
            "split_seed": args.split_seed,
            "data_seed": args.data_seed,
            "channel_dropout_p": args.channel_dropout_p,
            "channel_dropout_expected_channels_per_example": 32 * args.channel_dropout_p,
            "pre_stimulus_mask_samples": args.pre_stimulus_mask_samples,
            "expected_time_samples": args.expected_time_samples,
            "per_window_channel_normalize": args.per_window_channel_normalize,
            "pre_stimulus_mask_policy": (
                "zero first samples after existing preprocessing in train, validation, and retrieval"
                if args.pre_stimulus_mask_samples else "disabled"
            ),
            "source_subject_adversary": {
                "enabled": bool(args.subject_adversary_strength),
                "gradient_reversal_strength": args.subject_adversary_strength,
                "hidden_width": args.subject_adversary_hidden_width,
                "label_policy": "source participant labels used in training loss only; validation and inference receive only EEG",
            },
            "batch_size_override": args.batch_size,
            "objective": {
                "name": args.objective,
                "gallery": None if args.objective != "gallery-infonce" else {
                    "targets": str(args.gallery_targets),
                    "targets_sha256": _sha256(args.gallery_targets),
                    "n_classes": int(len(gallery_rows)),
                    "temperature": args.gallery_temperature,
                    "policy": "cross-entropy over all L2-normalized training-image targets; fixed temperature; no parameters; buffer not checkpointed",
                },
                "temperature": args.contrastive_temperature if args.objective == "multi-positive-infonce" else None,
                "normalization": "L2-normalize predictions and targets" if args.objective == "multi-positive-infonce" else "resolved NeuralBench ClipLoss policy",
                "positive_policy": (
                    "all equal retained fixed targets within absolute tolerance 1e-6; image identity only"
                    if args.objective == "multi-positive-infonce" else "one diagonal pair per stock ClipLoss row"
                ),
                "runtime_override": args.objective != "clip-single-positive",
            },
            "augmentation": None if not (args.augment_max_shift or args.augment_noise_std) else {
                "max_shift_samples": args.augment_max_shift,
                "noise_std_fraction_of_channel_std": args.augment_noise_std,
                "policy": "training only, per example, before per-window normalization and the leading mask; edge-replicated integer time shift then Gaussian noise",
            },
            "repetition_averaging": None if not args.repeat_average_prob else {
                "average_prob": args.repeat_average_prob,
                "max_repeats": args.repeat_average_max,
                "policy": "training only; with this probability an example's EEG is the mean of k (uniform 2..min(max, group size)) per-window-standardized repeats of the same (participant, image), itself included; model normalization and mask run afterwards",
            },
            "cross_subject_batches": None if not args.cross_subject_k else {
                "k": args.cross_subject_k,
                "consistency_weight": args.consistency_weight,
                "policy": "training batches of batch_size/k images x k windows from k different participants; image loss = "
                          "stock ClipLoss scores (norm y, fixed scale) against the batch's unique image targets, so repeats of "
                          "an image are not negatives; plus consistency_weight x cross-participant prediction retrieval "
                          "(multi-positive over the other windows of the same image); validation loader and evaluation unchanged",
            },
            "aux_head": None if not args.aux_weight else {
                "weight": args.aux_weight,
                "targets": str(args.aux_targets),
                "targets_sha256": _sha256(args.aux_targets),
                "policy": "training-only linear head (module attribute aux_head, outside model.*) on the flattened input of the network's final layer, trained with the stock ClipLoss against the auxiliary targets and added to the main loss with this weight; not packaged, not used at evaluation",
            },
            "alt_targets": None if not args.alt_target_prob else {
                "probability": args.alt_target_prob,
                "targets": str(args.alt_targets),
                "targets_sha256": _sha256(args.alt_targets),
                "policy": "per training window, with this probability the stock ClipLoss uses the window's image row of the alternative-target NPZ instead of its own target; training only; validation and evaluation targets unchanged",
            },
            "concept_blend": None if not args.concept_blend_alpha else {
                "alpha": args.concept_blend_alpha,
                "targets": str(args.gallery_targets),
                "targets_sha256": _sha256(args.gallery_targets),
                "concept_metadata": str(args.concept_metadata),
                "policy": "stock ClipLoss against normalize((1-a)*normalize(target) + a*mean normalized target of the same THINGS concept over training-split images); training only; validation and evaluation targets unchanged",
            },
            "regression": None if not args.regression_weight else {
                "weight": args.regression_weight,
                "targets": str(args.gallery_targets),
                "targets_sha256": _sha256(args.gallery_targets),
                "policy": "auxiliary mean(1 - cos(pred, normalize(target) - mean normalized training-image target)), added to the stock ClipLoss; training only; no parameters",
            },
            "soft_target": None if not args.soft_target_weight else {
                "weight": args.soft_target_weight,
                "temperature": args.soft_target_temperature,
                "targets": str(args.gallery_targets),
                "targets_sha256": _sha256(args.gallery_targets),
                "n_gallery_images": int(len(gallery_rows)),
                "policy": "auxiliary KL(soft || prediction) over mean-centered training-image targets, added to the stock ClipLoss; training only; no parameters",
            },
            "distillation": None if args.distill_teacher_checkpoint is None else {
                "teacher_checkpoint": str(args.distill_teacher_checkpoint),
                "teacher_sha256": _sha256(args.distill_teacher_checkpoint),
                "weight": args.distill_weight,
                "temperature": args.distill_temperature,
                "policy": "training-only KL over current-batch teacher/student similarities to fixed targets; teacher excluded from student checkpoint and inference",
            },
        },
        "review_epochs": [epoch for epoch in (20, args.epochs) if epoch <= args.epochs],
        "manifest_file": None if args.manifest_file is None else {
            "path": str(args.manifest_file), "sha256": _sha256(args.manifest_file)
        },
        "init_checkpoint": None if init_state is None else {
            "path": init_state["path"], "sha256": init_state["sha256"],
            "epoch": init_state["epoch"], "global_step": init_state["global_step"],
            "channels": init_state["channels"],
        },
        "manifest_reference": None if manifest_reference is None else {
            "path": str(manifest_reference), "sha256": _sha256(manifest_reference)
        },
        "must_differ_from_manifest": None if different_manifest is None else {
            "path": str(different_manifest), "sha256": _sha256(different_manifest)
        },
        "selection": "maximize val/batch_inv_norm_rank_mean; test disabled",
        "checkpoint_policy": "full best and callback-managed last checkpoints plus explicit final-training.ckpt after fit; use the named final checkpoint for the terminal state",
        }, indent=2) + "\n", encoding="utf-8")

    def event(name: str, **data) -> None:
        with (args.output / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": name, "utc": datetime.now(timezone.utc).isoformat(), **data}) + "\n")

    class Audit(Callback):
        def on_train_epoch_start(self, trainer, module):
            self.started = time.perf_counter()

        def on_train_epoch_end(self, trainer, module):
            # Snapshot the trained weights before the following validation.
            # The ensuing validation event has the same global step, so this
            # produces a one-to-one, inspectable model/metric pairing without
            # relying on Lightning's delayed ModelCheckpoint bookkeeping.
            checkpoint = next(
                (item for item in trainer.callbacks if isinstance(item, ModelCheckpoint)), None
            )
            if checkpoint is None or checkpoint.dirpath is None:
                raise RuntimeError("Cannot save candidate snapshot without a checkpoint directory")
            candidates = Path(checkpoint.dirpath) / "candidates"
            candidates.mkdir(parents=True, exist_ok=True)
            candidate_path = candidates / f"candidate-step={trainer.global_step:05d}.ckpt"
            trainer.save_checkpoint(str(candidate_path), weights_only=False)
            event(
                "candidate_checkpoint",
                path=str(candidate_path), epoch=trainer.current_epoch,
                step=trainer.global_step,
                sha256=_sha256(candidate_path),
            )
            event("epoch", epoch=trainer.current_epoch, step=trainer.global_step,
                  elapsed_s=time.perf_counter() - self.started,
                  lr=trainer.optimizers[0].param_groups[0]["lr"])

        def on_validation_end(self, trainer, module):
            # ``on_validation_epoch_end`` runs before all metric-producing
            # callbacks have updated ``callback_metrics`` in this Lightning
            # stack.  Record at validation end so a candidate checkpoint is
            # paired to the score from that same completed validation pass.
            metrics = {key: float(value.item()) for key, value in trainer.callback_metrics.items() if value.numel() == 1}
            event("validation", epoch=trainer.current_epoch, step=trainer.global_step, metrics=metrics)

    class NonFiniteLossGuard(Callback):
        """Stop immediately instead of retaining a NaN training trajectory."""

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if isinstance(loss, torch.Tensor) and not torch.isfinite(loss).all():
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {trainer.current_epoch}, "
                    f"batch {batch_idx}, step {trainer.global_step}"
                )

    old_setup, old_fit, old_test = Experiment.setup_trainer, Experiment.fit, Experiment._test

    def setup(self, is_test=False, limit_train_batches=None):
        trainer = old_setup(self, is_test=is_test, limit_train_batches=limit_train_batches)
        if not is_test:
            trainer.check_val_every_n_epoch = 1
            for callback in trainer.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.save_weights_only = False
                    callback.save_last = True
                    # NeuralBench's fixed ``best.ckpt`` name can make the
                    # callback's selected score and serialized checkpoint
                    # provenance ambiguous at late improvements. Unique names
                    # retain the selected state without overwrite collisions.
                    callback.filename = "selected-epoch={epoch:02d}-step={step:05d}"
                    callback.auto_insert_metric_name = False
                    callback.enable_version_counter = True
            trainer.callbacks.insert(0, Audit())
            if args.abort_on_nonfinite:
                trainer.callbacks.insert(0, NonFiniteLossGuard())
        return trainer

    def fit(self, trainer, train_loader, valid_loader):
        assert self._brain_module is not None
        if args.objective == "multi-positive-infonce":
            # The resolved NeuralBench config still names its registered
            # ClipLoss. This explicit runtime replacement is persisted in
            # design.json and events.jsonl, and has no trainable parameters,
            # so it is safe to restore from a full-state checkpoint.
            self._brain_module.loss = MultiPositiveInfoNCELoss(
                temperature=args.contrastive_temperature
            )
            event(
                "objective_override",
                objective="symmetric_multi_positive_infonce",
                temperature=args.contrastive_temperature,
                normalization="L2 normalize predictions and fixed targets",
                positive_policy="equal fixed target vectors within absolute tolerance 1e-6; image identity only",
                baseline_difference="stock ClipLoss has one diagonal positive and treats duplicate targets as negatives",
            )
        if args.objective == "gallery-infonce":
            gallery_tensor = torch.from_numpy(gallery_data["gallery"][gallery_rows])
            gallery_loss = GalleryInfoNCELoss(gallery_tensor, args.gallery_temperature)
            class_of = {path: row for row, path in enumerate(manifest["split"]["train_images"])}
            original_run_step = self._brain_module._run_step
            verified = {"done": False}

            def gallery_training_step(module, batch, batch_idx):
                _, prediction, targets = original_run_step(batch, step_name="train", batch_idx=batch_idx)
                if gallery_loss.gallery.device != prediction.device:
                    gallery_loss.to(prediction.device)
                classes = torch.tensor(
                    [class_of[str(segment.trigger.filepath)] for segment in batch.segments],
                    device=prediction.device, dtype=torch.long,
                )
                if not verified["done"]:
                    # The gallery row of each window must be its own target.
                    expected = F.normalize(targets.float(), dim=-1)
                    if not torch.allclose(gallery_loss.gallery[classes], expected, atol=1e-3):
                        raise RuntimeError("Gallery rows do not match the batch targets; check gallery provenance")
                    verified["done"] = True
                loss = gallery_loss(prediction, classes)
                module.log("train/gallery_loss", loss, on_step=True, on_epoch=True, logger=True,
                           prog_bar=True, batch_size=classes.numel())
                return loss

            self._brain_module.training_step = MethodType(gallery_training_step, self._brain_module)
            event(
                "objective_override",
                objective="gallery_infonce",
                temperature=args.gallery_temperature,
                n_classes=int(len(gallery_rows)),
                gallery_targets=str(args.gallery_targets),
                gallery_targets_sha256=_sha256(args.gallery_targets),
                policy="cross-entropy over all training-image targets for every window; stock ClipLoss value is computed for logging only",
            )
        if args.pre_stimulus_mask_samples or args.per_window_channel_normalize:
            # ``BrainModule.augmentation`` runs only in training mode. Patch
            # input assembly so this stateless transform applies equally to
            # training, validation, and later full-gallery evaluation. Normalize
            # first; then preserve the promoted leading temporal mask as zero.
            temporal_mask = (
                PreStimulusZeroMask(args.pre_stimulus_mask_samples, args.expected_time_samples)
                if args.pre_stimulus_mask_samples else None
            )
            window_normalizer = PerWindowChannelNormalize() if args.per_window_channel_normalize else None
            original_forward_inputs = self._brain_module._forward_inputs

            def transformed_forward_inputs(module, batch):
                inputs = original_forward_inputs(batch)
                neuro = inputs[module._input_name]
                if window_normalizer is not None:
                    neuro = window_normalizer(neuro)
                if temporal_mask is not None:
                    neuro = temporal_mask(neuro)
                inputs[module._input_name] = neuro
                return inputs

            self._brain_module._forward_inputs = MethodType(transformed_forward_inputs, self._brain_module)
            if window_normalizer is not None:
                event(
                    "per_window_channel_normalization",
                    std_floor=window_normalizer.std_floor,
                    policy="post-preprocessing, per-window/per-channel temporal standardization; train, validation, and retrieval; no identity or cross-window state",
                )
            if temporal_mask is not None:
                event(
                    "pre_stimulus_zero_mask",
                    masked_samples=args.pre_stimulus_mask_samples,
                    expected_time_samples=args.expected_time_samples,
                    masked_interval_s=[-0.2, 0.0],
                    policy="applied after per-window normalization; train, validation, and retrieval; shape preserved",
                )
        if args.channel_dropout_p:
            # ``BrainModule`` invokes its augmentation only in training mode,
            # after data preprocessing and before the model forward pass.
            self._brain_module.augmentation = ChannelDropout(args.channel_dropout_p)
            event(
                "channel_dropout",
                probability=args.channel_dropout_p,
                expected_channels_per_32_channel_example=32 * args.channel_dropout_p,
                policy="training-only; whole channel constant across window; zero mask",
            )
        if args.augment_max_shift or args.augment_noise_std:
            # Same hook as channel dropout: BrainModule applies it in training
            # mode only, inside _forward_inputs and so before the stateless
            # normalization and leading mask installed above.
            self._brain_module.augmentation = TemporalShiftNoise(args.augment_max_shift, args.augment_noise_std)
            event(
                "temporal_shift_noise_augmentation",
                max_shift_samples=args.augment_max_shift,
                noise_std_fraction_of_channel_std=args.augment_noise_std,
                policy="training-only; per-example uniform integer shift (edge-replicated) then scaled Gaussian noise; before normalization and mask",
            )
        if args.soft_target_weight:
            assert gallery_data is not None and gallery_rows is not None
            soft_loss = SoftGalleryTargetLoss(
                torch.from_numpy(gallery_data["gallery"][gallery_rows]), args.soft_target_temperature
            )
            original_soft_run_step = self._brain_module._run_step

            def soft_target_training_step(module, batch, batch_idx):
                retrieval_loss, prediction, targets = original_soft_run_step(batch, step_name="train", batch_idx=batch_idx)
                if soft_loss.centered.device != prediction.device:
                    soft_loss.to(prediction.device)
                if targets.ndim == 3 and targets.shape[1] == 1:
                    targets = targets.squeeze(1)
                kl = soft_loss(prediction, targets)
                total = retrieval_loss + args.soft_target_weight * kl
                module.log("train/soft_target_kl", kl, on_step=True, on_epoch=True, logger=True,
                           prog_bar=False, batch_size=targets.shape[0])
                module.log("train/loss_total", total, on_step=True, on_epoch=True, logger=True,
                           prog_bar=True, batch_size=targets.shape[0])
                return total

            self._brain_module.training_step = MethodType(soft_target_training_step, self._brain_module)
        if args.aux_weight:
            assert gallery_data is not None and gallery_rows is not None
            aux = np.load(args.aux_targets, allow_pickle=False)
            if list(aux["gallery_paths"]) != list(gallery_data["gallery_paths"]):
                raise RuntimeError("--aux-targets rows must align with --gallery-targets rows")
            aux_targets = torch.from_numpy(aux["gallery"][gallery_rows]).float()
            own_targets_aux = F.normalize(torch.from_numpy(gallery_data["gallery"][gallery_rows]).float(), dim=-1)
            aux_cos = float((F.normalize(aux_targets, dim=-1) * own_targets_aux).sum(-1).mean())
            network = self._brain_module.model
            captured: dict[str, torch.Tensor] = {}
            network.final_layer.register_forward_pre_hook(lambda _module, inputs: captured.__setitem__("x", inputs[0]))
            n_chans = len(self.data.neuro._channels)
            was_training = network.training
            network.eval()
            with torch.no_grad():
                network(torch.zeros(2, n_chans, 120))
            network.train(was_training)
            aux_width = int(captured["x"][0].numel())
            self._brain_module.aux_head = nn.Linear(aux_width, int(aux_targets.shape[1]))
            aux_class_of = {str(path): row for row, path in enumerate(manifest["split"]["train_images"])}
            original_aux_run_step = self._brain_module._run_step
            aux_verified = {"done": False}

            def aux_head_training_step(module, batch, batch_idx):
                nonlocal aux_targets, own_targets_aux
                retrieval_loss, prediction, targets = original_aux_run_step(batch, step_name="train", batch_idx=batch_idx)
                if aux_targets.device != prediction.device:
                    aux_targets, own_targets_aux = aux_targets.to(prediction.device), own_targets_aux.to(prediction.device)
                if targets.ndim == 3 and targets.shape[1] == 1:
                    targets = targets.squeeze(1)
                rows = torch.tensor([aux_class_of[str(segment.trigger.filepath)] for segment in batch.segments],
                                    device=prediction.device, dtype=torch.long)
                if not aux_verified["done"]:
                    if not torch.allclose(own_targets_aux[rows], F.normalize(targets.float(), dim=-1), atol=1e-3):
                        raise RuntimeError("Training rows do not match the batch targets; check gallery provenance")
                    aux_verified["done"] = True
                features = captured["x"].flatten(1)
                aux_loss = module.loss(module.aux_head(features), aux_targets[rows].to(features.dtype))
                total = retrieval_loss + args.aux_weight * aux_loss
                module.log("train/aux_head_loss", aux_loss, on_step=True, on_epoch=True, logger=True,
                           prog_bar=False, batch_size=rows.numel())
                module.log("train/loss_total", total, on_step=True, on_epoch=True, logger=True,
                           prog_bar=True, batch_size=rows.numel())
                return total

            self._brain_module.training_step = MethodType(aux_head_training_step, self._brain_module)
            event(
                "auxiliary_head",
                weight=args.aux_weight,
                aux_targets=str(args.aux_targets),
                aux_targets_sha256=_sha256(args.aux_targets),
                feature_width=aux_width,
                mean_cos_aux_to_main_target=aux_cos,
                policy="training-only; head outside model.*; final layer and evaluation unchanged",
            )
        if args.alt_target_prob:
            assert gallery_data is not None and gallery_rows is not None
            alt = np.load(args.alt_targets, allow_pickle=False)
            if list(alt["gallery_paths"]) != list(gallery_data["gallery_paths"]):
                raise RuntimeError("--alt-targets rows must align with --gallery-targets rows")
            own_targets = F.normalize(torch.from_numpy(gallery_data["gallery"][gallery_rows]).float(), dim=-1)
            alt_targets = torch.from_numpy(alt["gallery"][gallery_rows]).float()
            alt_cos = float((F.normalize(alt_targets, dim=-1) * own_targets).sum(-1).mean())
            alt_class_of = {str(path): row for row, path in enumerate(manifest["split"]["train_images"])}
            original_alt_run_step = self._brain_module._run_step
            alt_verified = {"done": False}

            def alt_target_training_step(module, batch, batch_idx):
                nonlocal own_targets, alt_targets
                _, prediction, targets = original_alt_run_step(batch, step_name="train", batch_idx=batch_idx)
                if alt_targets.device != prediction.device:
                    own_targets, alt_targets = own_targets.to(prediction.device), alt_targets.to(prediction.device)
                if targets.ndim == 3 and targets.shape[1] == 1:
                    targets = targets.squeeze(1)
                rows = torch.tensor([alt_class_of[str(segment.trigger.filepath)] for segment in batch.segments],
                                    device=prediction.device, dtype=torch.long)
                if not alt_verified["done"]:
                    if not torch.allclose(own_targets[rows], F.normalize(targets.float(), dim=-1), atol=1e-3):
                        raise RuntimeError("Training rows do not match the batch targets; check gallery provenance")
                    alt_verified["done"] = True
                use_alt = torch.rand(rows.numel(), device=prediction.device) < args.alt_target_prob
                chosen = torch.where(use_alt[:, None], alt_targets[rows], targets.float())
                loss = module.loss(prediction, chosen.to(prediction.dtype))
                module.log("train/alt_target_loss", loss, on_step=True, on_epoch=True, logger=True,
                           prog_bar=True, batch_size=rows.numel())
                return loss

            self._brain_module.training_step = MethodType(alt_target_training_step, self._brain_module)
            event(
                "alt_target_augmentation",
                probability=args.alt_target_prob,
                alt_targets=str(args.alt_targets),
                alt_targets_sha256=_sha256(args.alt_targets),
                mean_cos_alt_to_own=alt_cos,
                n_training_images=int(len(gallery_rows)),
            )
        if args.concept_blend_alpha:
            assert gallery_data is not None and gallery_rows is not None
            meta = np.load(args.concept_metadata, allow_pickle=True).item()
            train_concepts = list(meta["train_img_concepts"])
            if len(train_concepts) != 16540:
                raise RuntimeError("Expected 16,540 Gifford training-image concepts")
            train_paths = manifest["split"]["train_images"]
            normalized = F.normalize(torch.from_numpy(gallery_data["gallery"][gallery_rows]).float(), dim=-1)
            concept_of = []
            for path in train_paths:
                index = int(Path(str(path).replace("\\", "/")).stem)
                concept_of.append(train_concepts[index] if index < 16540 else f"test-{index}")
            names = sorted(set(concept_of))
            concept_id = torch.tensor([names.index(c) for c in concept_of])
            sums = torch.zeros(len(names), normalized.shape[1]).index_add_(0, concept_id, normalized)
            counts = torch.bincount(concept_id, minlength=len(names)).float()
            means = sums / counts[:, None]
            alpha = args.concept_blend_alpha
            blended = F.normalize((1 - alpha) * normalized + alpha * means[concept_id], dim=-1)
            blend_class_of = {str(path): row for row, path in enumerate(train_paths)}
            original_blend_run_step = self._brain_module._run_step
            blend_verified = {"done": False}

            def concept_blend_training_step(module, batch, batch_idx):
                nonlocal blended
                _, prediction, targets = original_blend_run_step(batch, step_name="train", batch_idx=batch_idx)
                if blended.device != prediction.device:
                    blended = blended.to(prediction.device)
                if targets.ndim == 3 and targets.shape[1] == 1:
                    targets = targets.squeeze(1)
                rows = torch.tensor([blend_class_of[str(segment.trigger.filepath)] for segment in batch.segments],
                                    device=prediction.device, dtype=torch.long)
                if not blend_verified["done"]:
                    # Each window's own normalized target must equal its training-row target.
                    own = F.normalize(targets.float(), dim=-1)
                    if not torch.allclose(normalized.to(prediction.device)[rows], own, atol=1e-3):
                        raise RuntimeError("Training rows do not match the batch targets; check gallery provenance")
                    blend_verified["done"] = True
                loss = module.loss(prediction, blended[rows].to(prediction.dtype))
                module.log("train/concept_blend_loss", loss, on_step=True, on_epoch=True, logger=True,
                           prog_bar=True, batch_size=rows.numel())
                return loss

            self._brain_module.training_step = MethodType(concept_blend_training_step, self._brain_module)
            event(
                "concept_blend_targets",
                alpha=alpha,
                n_training_images=int(len(train_paths)),
                n_concepts=len(names),
                min_images_per_concept=int(counts.min()),
                max_images_per_concept=int(counts.max()),
                mean_cos_blend_to_own=float((blended * normalized).sum(-1).mean()),
                gallery_targets=str(args.gallery_targets),
                gallery_targets_sha256=_sha256(args.gallery_targets),
            )
        if args.regression_weight:
            assert gallery_data is not None and gallery_rows is not None
            # Raw targets share a large common component (cosine about 0.8 with
            # their mean), so regress toward the centered target direction.
            target_mean = F.normalize(torch.from_numpy(gallery_data["gallery"][gallery_rows]).float(), dim=-1).mean(dim=0)
            original_regression_run_step = self._brain_module._run_step

            def regression_training_step(module, batch, batch_idx):
                nonlocal target_mean
                retrieval_loss, prediction, targets = original_regression_run_step(batch, step_name="train", batch_idx=batch_idx)
                if target_mean.device != prediction.device:
                    target_mean = target_mean.to(prediction.device)
                if targets.ndim == 3 and targets.shape[1] == 1:
                    targets = targets.squeeze(1)
                centered = F.normalize(targets.float(), dim=-1) - target_mean
                regression = (1.0 - F.cosine_similarity(prediction.float(), centered, dim=-1)).mean()
                total = retrieval_loss + args.regression_weight * regression
                module.log("train/regression_loss", regression, on_step=True, on_epoch=True, logger=True,
                           prog_bar=False, batch_size=targets.shape[0])
                module.log("train/loss_total", total, on_step=True, on_epoch=True, logger=True,
                           prog_bar=True, batch_size=targets.shape[0])
                return total

            self._brain_module.training_step = MethodType(regression_training_step, self._brain_module)
            event(
                "centered_cosine_regression_auxiliary",
                weight=args.regression_weight,
                n_gallery_images=int(len(gallery_rows)),
                gallery_targets=str(args.gallery_targets),
                gallery_targets_sha256=_sha256(args.gallery_targets),
                policy="stock ClipLoss + weight x mean(1 - cos(pred, normalize(target) - mean normalized training-image target)); training only; no parameters",
            )
            event(
                "soft_target_auxiliary",
                weight=args.soft_target_weight,
                temperature=args.soft_target_temperature,
                n_gallery_images=int(len(gallery_rows)),
                gallery_targets=str(args.gallery_targets),
                gallery_targets_sha256=_sha256(args.gallery_targets),
                policy="stock ClipLoss + weight x KL(soft DINOv2-neighbour labels || prediction distribution) over mean-centered training-image targets",
            )
        if args.distill_teacher_checkpoint is not None:
            # Keep the teacher out of BrainModule's registered children so its
            # tensors cannot leak into student checkpoints or inference.
            teacher_state = torch.load(
                args.distill_teacher_checkpoint, map_location="cpu", weights_only=False
            )
            teacher_model_state = {
                key.removeprefix("model."): value
                for key, value in teacher_state.get("state_dict", {}).items()
                if key.startswith("model.")
            }
            if not teacher_model_state:
                raise RuntimeError("Distillation teacher checkpoint contains no BrainModule model state")
            teacher_model = copy.deepcopy(self._brain_module.model)
            teacher_model.load_state_dict(teacher_model_state, strict=True)
            teacher_model.requires_grad_(False)
            teacher_model.eval()
            original_run_step = self._brain_module._run_step

            def distillation_training_step(module, batch, batch_idx):
                retrieval_loss, student_prediction, targets = original_run_step(
                    batch, step_name="train", batch_idx=batch_idx
                )
                # _forward_inputs includes the configured stateless transform;
                # no training augmentation is active in NB-058. The copied
                # teacher stays a closure, never a serialized child module.
                inputs = module._forward_inputs(batch)
                teacher_parameter = next(teacher_model.parameters(), None)
                if teacher_parameter is not None and teacher_parameter.device != student_prediction.device:
                    teacher_model.to(student_prediction.device)
                teacher_model.eval()
                with torch.no_grad():
                    teacher_prediction = teacher_model(**inputs)
                if teacher_prediction.shape != student_prediction.shape or targets.shape != student_prediction.shape:
                    raise RuntimeError(
                        "Distillation requires matching window-level teacher, student, and target embeddings; got "
                        f"teacher={tuple(teacher_prediction.shape)}, student={tuple(student_prediction.shape)}, "
                        f"targets={tuple(targets.shape)}"
                    )
                teacher_scores = F.normalize(teacher_prediction, dim=-1) @ F.normalize(targets, dim=-1).transpose(0, 1)
                student_scores = F.normalize(student_prediction, dim=-1) @ F.normalize(targets, dim=-1).transpose(0, 1)
                temperature = args.distill_temperature
                distillation_loss = F.kl_div(
                    F.log_softmax(student_scores / temperature, dim=-1),
                    F.softmax(teacher_scores / temperature, dim=-1),
                    reduction="batchmean",
                ) * (temperature ** 2)
                total_loss = retrieval_loss + args.distill_weight * distillation_loss
                module.log("train/distillation_loss", distillation_loss, on_step=True, on_epoch=True,
                           logger=True, prog_bar=False, batch_size=targets.shape[0])
                module.log("train/loss_total", total_loss, on_step=True, on_epoch=True,
                           logger=True, prog_bar=True, batch_size=targets.shape[0])
                return total_loss

            self._brain_module.training_step = MethodType(
                distillation_training_step, self._brain_module
            )
            event(
                "self_distillation",
                teacher_checkpoint=str(args.distill_teacher_checkpoint),
                teacher_sha256=_sha256(args.distill_teacher_checkpoint),
                teacher_epoch=teacher_state.get("epoch"),
                teacher_step=teacher_state.get("global_step"),
                weight=args.distill_weight,
                temperature=args.distill_temperature,
                policy="training only; frozen teacher, same transformed EEG input, batch-target similarity KL; teacher excluded from student checkpoint and inference",
            )
        if args.subject_adversary_strength:
            # The subject encoder is prepared from all public events before
            # loaders are built, so its label space is fixed and must cover the
            # 20 Xu2025 participants.  The strict manifest makes only 16 of
            # these labels available to optimization.  Validation/test labels
            # never enter this loss or the model forward path.
            subject_encoder = self.data._subject_id
            n_subjects = getattr(subject_encoder, "_n_classes", 0)
            if n_subjects != 20:
                raise RuntimeError(
                    "Source-subject adversary expects the 20-participant Xu2025 label space, "
                    f"found {n_subjects} classes"
                )
            # The strict image task's target extractor is fixed at this width.
            # Do not draw a probe batch here: that would consume a shuffled
            # training batch and silently change the predeclared data order.
            output_width = 1536
            source_subjects = manifest["split"]["train_subjects"]
            label_to_id = getattr(subject_encoder, "_label_to_ind", {})
            if set(source_subjects) - set(label_to_id):
                raise RuntimeError("Strict manifest source participants are missing from the prepared label encoder")
            # Map the global 20-participant encoder to contiguous source-only
            # classes.  Four held-out participant classes therefore cannot
            # become a shortcut for maximizing the reversed loss.
            subject_to_source_class = torch.full((n_subjects,), -1, dtype=torch.long)
            for source_class, subject in enumerate(source_subjects):
                subject_to_source_class[label_to_id[subject]] = source_class
            adversary = SourceSubjectAdversary(
                embedding_width=output_width,
                hidden_width=args.subject_adversary_hidden_width,
                n_subjects=len(source_subjects),
            )
            self._brain_module.subject_adversary = adversary
            original_run_step = self._brain_module._run_step

            def adversarial_training_step(module, batch, batch_idx):
                retrieval_loss, prediction, _ = original_run_step(
                    batch, step_name="train", batch_idx=batch_idx
                )
                if prediction.ndim != 2:
                    raise RuntimeError(
                        "Source-subject adversary requires a window-level (batch, embedding) prediction"
                    )
                subject_ids = batch.data["subject_id"].reshape(-1).long()
                if subject_ids.numel() != prediction.shape[0]:
                    raise RuntimeError("Source participant labels do not match the prediction batch size")
                if subject_ids.min().item() < 0 or subject_ids.max().item() >= n_subjects:
                    raise RuntimeError("Source participant label is outside the prepared 20-subject label space")
                source_classes = subject_to_source_class.to(subject_ids.device)[subject_ids]
                if (source_classes < 0).any():
                    raise RuntimeError("A held-out participant reached the source-only training loader")
                logits = module.subject_adversary(prediction, args.subject_adversary_strength)
                adversary_loss = F.cross_entropy(logits, source_classes)
                adversary_accuracy = (logits.argmax(dim=1) == source_classes).float().mean()
                total_loss = retrieval_loss + adversary_loss
                module.log("train/source_subject_adversary_loss", adversary_loss,
                           on_step=True, on_epoch=True, logger=True, prog_bar=False,
                           batch_size=source_classes.numel())
                module.log("train/source_subject_adversary_acc", adversary_accuracy,
                           on_step=True, on_epoch=True, logger=True, prog_bar=False,
                           batch_size=source_classes.numel())
                module.log("train/loss_total", total_loss, on_step=True, on_epoch=True,
                           logger=True, prog_bar=True, batch_size=source_classes.numel())
                return total_loss

            self._brain_module.training_step = MethodType(
                adversarial_training_step, self._brain_module
            )
            event(
                "source_subject_adversary",
                gradient_reversal_strength=args.subject_adversary_strength,
                hidden_width=args.subject_adversary_hidden_width,
                n_subject_label_classes=n_subjects,
                active_source_classes=len(source_subjects),
                input="predicted 1536-dimensional image embedding",
                policy="training loss only; no subject identity supplied in validation or inference",
            )
        input_channels = [str(name) for name in self.data.neuro._channels]
        if args.resume is None:
            event("input_channels", names=input_channels, n=len(input_channels))
        if init_state is not None and args.resume is None:
            apply_init_checkpoint(self._brain_module.model, init_state, input_channels)
            event("init_checkpoint", path=init_state["path"], sha256=init_state["sha256"],
                  epoch=init_state["epoch"], global_step=init_state["global_step"],
                  policy="strict load of model.* weights before the first validation; optimizer and schedule start fresh")
        # Let ``trainer.fit(..., ckpt_path=...)`` restore the model and trainer
        # state before its next validation. A preliminary validation here would
        # otherwise evaluate freshly initialized weights on a resume.
        if self.validate_before_training and args.resume is None:
            trainer.validate(model=self._brain_module, dataloaders=[valid_loader])
        if args.resume is not None:
            event(
                "resume",
                checkpoint=str(args.resume),
                checkpoint_epoch=resume_state["epoch"],
                checkpoint_step=resume_state["global_step"],
            )
        if args.cross_subject_k:
            cs_sampler = CrossSubjectBatchSampler(
                train_loader.dataset.segments, train_loader.batch_size, args.cross_subject_k, seed=args.data_seed + 93,
            )
            train_loader = torch.utils.data.DataLoader(
                train_loader.dataset, batch_sampler=cs_sampler, collate_fn=train_loader.collate_fn,
                num_workers=train_loader.num_workers, pin_memory=train_loader.pin_memory,
            )
            original_cs_run_step = self._brain_module._run_step
            cs_verified = {"done": False}
            k = args.cross_subject_k

            def cross_subject_training_step(module, batch, batch_idx):
                _, prediction, targets = original_cs_run_step(batch, step_name="train", batch_idx=batch_idx)
                if targets.ndim == 3 and targets.shape[1] == 1:
                    targets = targets.squeeze(1)
                paths = [str(segment.trigger.filepath) for segment in batch.segments]
                names = sorted(set(paths))
                position = {name: i for i, name in enumerate(names)}
                group = torch.tensor([position[path] for path in paths], device=prediction.device, dtype=torch.long)
                first = torch.tensor([paths.index(name) for name in names], device=prediction.device, dtype=torch.long)
                unique_targets = targets[first].to(prediction.dtype)
                if not cs_verified["done"]:
                    subjects = [str(segment.trigger.extra["subject"]) for segment in batch.segments]
                    counts = torch.bincount(group, minlength=len(names))
                    if len(names) * k != len(paths) or not bool((counts == k).all()):
                        raise RuntimeError("Cross-subject batch does not hold images x k windows")
                    for name in names:
                        if len({subjects[i] for i, path in enumerate(paths) if path == name}) != k:
                            raise RuntimeError("Windows of one image do not come from k different participants")
                    if not torch.allclose(F.normalize(targets.float(), dim=-1),
                                          F.normalize(unique_targets.float(), dim=-1)[group], atol=1e-5):
                        raise RuntimeError("Windows of one image carry different targets")
                    cs_verified["done"] = True
                # Stock scoring (norm 'y', fixed unit scale) against each image once.
                scores = module.loss.get_scores(prediction, unique_targets)
                image_loss = F.cross_entropy(scores, group)
                total = image_loss
                if args.consistency_weight:
                    pair = module.loss.get_scores(prediction, prediction)
                    self_mask = torch.eye(len(paths), device=prediction.device, dtype=torch.bool)
                    same = (group[:, None] == group[None, :]) & ~self_mask
                    pair = pair.masked_fill(self_mask, float("-inf"))
                    positive = torch.logsumexp(pair.masked_fill(~same, float("-inf")), dim=1)
                    consistency = (torch.logsumexp(pair, dim=1) - positive).mean()
                    total = image_loss + args.consistency_weight * consistency
                    module.log("train/consistency_loss", consistency, on_step=True, on_epoch=True, logger=True,
                               prog_bar=False, batch_size=len(paths))
                module.log("train/image_loss", image_loss, on_step=True, on_epoch=True, logger=True,
                           prog_bar=False, batch_size=len(paths))
                module.log("train/loss_total", total, on_step=True, on_epoch=True, logger=True,
                           prog_bar=True, batch_size=len(paths))
                return total

            self._brain_module.training_step = MethodType(cross_subject_training_step, self._brain_module)
            event(
                "cross_subject_batches",
                k=k,
                images_per_batch=cs_sampler.images_per_batch,
                batches_per_epoch=cs_sampler.n_batches,
                eligible_images=len(cs_sampler.images),
                excluded_images=cs_sampler.n_images_excluded,
                consistency_weight=args.consistency_weight,
                seed=args.data_seed + 93,
            )
        if args.repeat_average_prob:
            if train_loader.num_workers:
                raise RuntimeError("Repetition averaging assumes num_workers=0 (one generator in the main process)")
            base_dataset = train_loader.dataset
            averaging = RepetitionAveragingDataset(
                base_dataset, "neuro", args.repeat_average_prob,
                args.repeat_average_max, seed=args.data_seed + 92,
            )
            # Reuse the original sampler (and its generator) so the order of
            # anchor windows is exactly the baseline's.
            train_loader = torch.utils.data.DataLoader(
                averaging, batch_size=train_loader.batch_size, sampler=train_loader.sampler,
                collate_fn=averaging.collate_fn, num_workers=0, drop_last=train_loader.drop_last,
                pin_memory=train_loader.pin_memory,
            )
            event(
                "repetition_averaging",
                average_prob=args.repeat_average_prob,
                max_repeats=args.repeat_average_max,
                eeg_key="neuro",
                n_train_windows=len(averaging),
                group_size_counts=averaging.group_size_counts,
                seed=args.data_seed + 92,
            )
        result = trainer.fit(
            model=self._brain_module,
            train_dataloaders=train_loader,
            val_dataloaders=valid_loader,
            ckpt_path=None if args.resume is None else str(args.resume),
        )
        # Select a snapshot whose weights were saved immediately before the
        # validation pass that measured its score. The installed callback can
        # serialize an epoch/step one validation behind its reported score.
        checkpoint = next(
            (callback for callback in trainer.callbacks if isinstance(callback, ModelCheckpoint)), None
        )
        if checkpoint is None or checkpoint.dirpath is None:
            raise RuntimeError("Training completed but no checkpoint directory is available")
        candidate_dir = Path(checkpoint.dirpath) / "candidates"
        validation_events = []
        events_path = args.output / "events.jsonl"
        if events_path.is_file():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                candidate = json.loads(line)
                value = candidate.get("metrics", {}).get("val/batch_inv_norm_rank_mean")
                if value is None or candidate.get("step", 0) <= 0:
                    continue
                path = candidate_dir / f"candidate-step={candidate['step']:05d}.ckpt"
                if path.is_file():
                    validation_events.append((float(value), candidate, path))
        if not validation_events:
            raise RuntimeError("Cannot select checkpoint: no validation event has a matching candidate snapshot")
        selected_score, selected_event, selected_path = max(validation_events, key=lambda item: item[0])
        selected_copy = Path(checkpoint.dirpath) / "selected.ckpt"
        shutil.copy2(selected_path, selected_copy)
        selected_state = torch.load(selected_path, map_location="cpu", weights_only=False)
        if selected_state["global_step"] != selected_event["step"]:
            raise RuntimeError("Candidate checkpoint global step does not match its validation event")
        provenance = {
            "selected_path": str(selected_path),
            "selected_copy": str(selected_copy),
            "selected_sha256": _sha256(selected_path),
            "selection_policy": "max validation rank among pre-validation candidate snapshots",
            "selected_score": selected_score,
            "checkpoint_state": {
                "epoch": selected_state["epoch"], "global_step": selected_state["global_step"],
            },
            "matching_validation_event": {
                "epoch": selected_event["epoch"], "step": selected_event["step"],
                "score": selected_event["metrics"]["val/batch_inv_norm_rank_mean"],
            },
            "state_matches_event_step": selected_state["global_step"] == selected_event["step"],
            "callback_best_score": None if checkpoint.best_model_score is None else float(checkpoint.best_model_score),
        }
        (args.output / "selected-checkpoint-provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        event("selected_checkpoint", **provenance)
        final_path = Path(checkpoint.dirpath) / "final-training.ckpt"
        trainer.save_checkpoint(str(final_path), weights_only=False)
        event("final_training_checkpoint", path=str(final_path), step=trainer.global_step)
        return result

    def skip_test(self, loaders, best_model_path):
        return {"test_skipped": True}

    Experiment.setup_trainer, Experiment.fit, Experiment._test = setup, fit, skip_test
    try:
        result = experiment.run()
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        checksums = {str(path): _sha256(path) for path in args.output.rglob("*.ckpt")}
        (args.output / "status.json").write_text(json.dumps({"status": "completed", "result": result,
            "checkpoints": checksums}, indent=2), encoding="utf-8")
    except BaseException as exc:
        (args.output / "status.json").write_text(json.dumps({"status": "failed", "error": repr(exc)}, indent=2), encoding="utf-8")
        raise
    finally:
        Experiment.setup_trainer, Experiment.fit, Experiment._test = old_setup, old_fit, old_test


if __name__ == "__main__":
    main()
