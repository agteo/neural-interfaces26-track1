"""Submission entry point for a per-window ensemble of normalized-and-masked EEGNets.

Self-contained (Codabench receives only this file and ``weights.pt``).  The
input transform is the Sealed-EEGNet contract shared by every member:
per-window, per-channel temporal standardization (population standard
deviation, floor 1e-4), then a leading 24-sample zero mask.

``weights.pt`` holds::

    {"format": "eegnet-ensemble-v1",
     "ch_names": [... training electrode order ...],
     "members": [{"name": str, "model_kwargs": {...}, "scale": float,
                  "state_dict": {EEGNet weights}}, ...]}

Each member's output is divided by its ``scale`` (that model's mean window
prediction norm, measured on public evaluation windows) and the scaled
outputs are averaged.  This is exactly ``ensemble_predictions.py
--per-window`` (ENS-002), so the scorer's per-query mean-then-normalize sees
the same predictions that were evaluated offline.  Channels are permuted by
name into the training order, as in the single-model wrapper.
"""

import torch
from braindecode.models import EEGNet

from benchmark_utils.base_solver import CompetSolver


EXPECTED_TIME_SAMPLES = 120
MASKED_SAMPLES = 24
STD_FLOOR = 1e-4
FORMAT = "eegnet-ensemble-v1"


def _canonical(name):
    name = str(name).strip()
    if name.upper().startswith("EEG "):
        name = name[4:]
    return name.split("-", 1)[0].strip().upper()


def channel_permutation(platform_names, training_names):
    """Index tensor so that ``X[:, perm]`` presents channels in training order (None = identity)."""
    if not platform_names or not training_names:
        return None
    if len(platform_names) != len(training_names):
        print(f"[EEGNet-ensemble] channel count mismatch: platform {len(platform_names)} vs "
              f"training {len(training_names)}; using native order")
        return None
    lookup = {}
    for index, name in enumerate(platform_names):
        lookup.setdefault(_canonical(name), index)
    perm = []
    for name in training_names:
        key = _canonical(name)
        if key not in lookup:
            print(f"[EEGNet-ensemble] channel {name!r} not found in platform channels "
                  f"{list(platform_names)}; using native order")
            return None
        perm.append(lookup[key])
    if len(set(perm)) != len(perm):
        print("[EEGNet-ensemble] platform channel names are not unique; using native order")
        return None
    if perm == list(range(len(perm))):
        return None
    print(f"[EEGNet-ensemble] permuting platform channels into training order: {perm}")
    return torch.tensor(perm, dtype=torch.long)


def _kwargs(raw):
    # The packager stores plain Python ints (sizes) and floats (drop_prob) as trained.
    return {str(key): value for key, value in dict(raw or {}).items()}


class EnsembleEEGNetImage:
    def __init__(self, n_chans, n_times, n_outputs, device, members):
        if n_times != EXPECTED_TIME_SAMPLES:
            raise ValueError(f"requires {EXPECTED_TIME_SAMPLES} time samples, got {n_times}")
        if not members:
            raise ValueError("ensemble has no members")
        self.device = device
        self.permutation = None
        self.nets, self.scales = [], []
        for member in members:
            net = EEGNet(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs,
                         **_kwargs(member.get("model_kwargs"))).to(device)
            state = {key.removeprefix("model."): value for key, value in member["state_dict"].items()}
            net.load_state_dict(state, strict=True)
            net.eval()
            scale = float(member["scale"])
            if not scale > 0:
                raise ValueError(f"member {member.get('name')} has non-positive scale {scale}")
            self.nets.append(net)
            self.scales.append(scale)

    @torch.inference_mode()
    def predict(self, X):
        X = X.to(self.device, dtype=torch.float32)
        if X.ndim != 3 or X.shape[-1] != EXPECTED_TIME_SAMPLES:
            raise ValueError(f"Expected EEG shaped (batch, channels, 120), got {tuple(X.shape)}")
        if self.permutation is not None:
            X = X[:, self.permutation.to(X.device), :]
        mean = X.mean(dim=-1, keepdim=True)
        std = X.std(dim=-1, keepdim=True, unbiased=False).clamp_min(STD_FLOOR)
        X = (X - mean) / std
        X[..., :MASKED_SAMPLES] = 0
        out = None
        for net, scale in zip(self.nets, self.scales):
            y = net(X) / scale
            out = y if out is None else out + y
        return out / len(self.nets)


class Solver(CompetSolver):
    name = "EEGNet-per-window-ensemble"
    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        checkpoint = torch.load(meta["submission_dir"] / "weights.pt", map_location=meta["device"], weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
            raise RuntimeError(f"weights.pt is not an {FORMAT} file")
        members = checkpoint["members"]
        print(f"[EEGNet-ensemble] {len(members)} members: {[m.get('name') for m in members]}")
        model = EnsembleEEGNetImage(meta["n_chans"], meta["n_times"], meta["n_outputs"], meta["device"], members)
        training_names = checkpoint.get("ch_names")
        platform_names = meta.get("ch_names")
        if training_names is None:
            print("[EEGNet-ensemble] weights carry no training channel names; using native order")
        else:
            print(f"[EEGNet-ensemble] platform channels: {platform_names}")
            model.permutation = channel_permutation(platform_names, [str(n) for n in training_names])
        return model
