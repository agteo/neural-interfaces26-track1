"""Submission entry point for the audited Sealed-EEGNet EEGNet checkpoint.

This file is intentionally self-contained because Codabench receives it inside
the submission ZIP.  It reproduces Sealed-EEGNet's inference contract exactly:
per-window, per-channel temporal standardization (population standard
deviation, floor 1e-4), followed by a leading 24-sample zero mask.

Two optional, stateless extras are read from ``weights.pt`` when present:

* ``ch_names``: the electrode order the network was trained with.  At load
  time the platform's ``meta["ch_names"]`` is matched to it by name and the
  input channels are permuted into the training order before the forward
  pass.  Without this the spatial filters would silently assume the hidden
  cohort's electrode order equals the public Alljoined-1.6M cache order.  If
  the names cannot be matched the native order is used and a warning is
  printed, so the submission never fails to load.
* ``center_vector``: a fixed 1536-dimensional vector derived from
  training-image targets only, subtracted from the L2-normalized prediction.
* ``model_kwargs``: braindecode EEGNet constructor overrides (for example
  ``{"F1": 32, "D": 4, "F2": 128}``) so a wider network is rebuilt exactly.
"""

import torch
from braindecode.models import EEGNet

from benchmark_utils.base_solver import CompetSolver


EXPECTED_TIME_SAMPLES = 120
MASKED_SAMPLES = 24
STD_FLOOR = 1e-4


def _canonical(name):
    name = str(name).strip()
    if name.upper().startswith("EEG "):
        name = name[4:]
    return name.split("-", 1)[0].strip().upper()


def _read_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def _load_neuralbench_weights(module, checkpoint, device):
    """Load the EEGNet weights; return (center_vector, training_ch_names)."""
    center, ch_names = None, None
    if isinstance(checkpoint, dict):
        center = checkpoint.get("center_vector")
        ch_names = checkpoint.get("ch_names")
    if center is not None:
        center = torch.as_tensor(center, dtype=torch.float32, device=device).reshape(-1)
        if center.numel() != getattr(module, "n_outputs", center.numel()):
            raise RuntimeError("center_vector does not match the model output width")
        if not torch.isfinite(center).all():
            raise RuntimeError("center_vector is not finite")
    if ch_names is not None:
        ch_names = [str(name) for name in ch_names]
    state = checkpoint.get("state_dict", checkpoint)
    expected = module.state_dict()
    if any(key.startswith("model.") for key in state):
        state = {
            key.removeprefix("model."): value
            for key, value in state.items()
            if key.startswith("model.")
        }
    state = {key: value for key, value in state.items() if key in expected}
    missing = sorted(set(expected) - set(state))
    if missing:
        raise RuntimeError(
            "The checkpoint does not match the Sealed-EEGNet EEGNet architecture. "
            f"Missing keys: {missing}"
        )
    module.load_state_dict(state, strict=True)
    return center, ch_names


def channel_permutation(platform_names, training_names):
    """Index tensor so that ``X[:, perm]`` presents channels in training order.

    Returns ``None`` (identity) when either list is missing, the counts differ,
    or any training channel cannot be found among the platform channels.
    """
    if not platform_names or not training_names:
        return None
    if len(platform_names) != len(training_names):
        print(f"[Sealed-EEGNet] channel count mismatch: platform {len(platform_names)} vs "
              f"training {len(training_names)}; using native order")
        return None
    lookup = {}
    for index, name in enumerate(platform_names):
        lookup.setdefault(_canonical(name), index)
    perm = []
    for name in training_names:
        key = _canonical(name)
        if key not in lookup:
            print(f"[Sealed-EEGNet] channel {name!r} not found in platform channels "
                  f"{list(platform_names)}; using native order")
            return None
        perm.append(lookup[key])
    if len(set(perm)) != len(perm):
        print("[Sealed-EEGNet] platform channel names are not unique; using native order")
        return None
    if perm == list(range(len(perm))):
        return None
    print(f"[Sealed-EEGNet] permuting platform channels into training order: {perm}")
    return torch.tensor(perm, dtype=torch.long)


class NormMaskEEGNetImage:
    def __init__(self, n_chans, n_times, n_outputs, device, model_kwargs=None):
        if n_times != EXPECTED_TIME_SAMPLES:
            raise ValueError(
                f"Sealed-EEGNet requires {EXPECTED_TIME_SAMPLES} time samples, got {n_times}"
            )
        self.device = device
        self.center = None
        self.permutation = None
        self.net = EEGNet(
            n_chans=n_chans,
            n_times=n_times,
            n_outputs=n_outputs,
            **(model_kwargs or {}),
        ).to(device)

    @torch.inference_mode()
    def predict(self, X):
        X = X.to(self.device, dtype=torch.float32)
        if X.ndim != 3 or X.shape[-1] != EXPECTED_TIME_SAMPLES:
            raise ValueError(
                "Expected EEG shaped (batch, channels, 120), got "
                f"{tuple(X.shape)}"
            )
        if self.permutation is not None:
            X = X[:, self.permutation.to(X.device), :]
        mean = X.mean(dim=-1, keepdim=True)
        std = X.std(dim=-1, keepdim=True, unbiased=False).clamp_min(STD_FLOOR)
        X = (X - mean) / std
        X[..., :MASKED_SAMPLES] = 0
        self.net.eval()
        out = self.net(X)
        if self.center is not None:
            out = torch.nn.functional.normalize(out, dim=-1) - self.center
        return out


class Solver(CompetSolver):
    name = "Sealed-EEGNet-normalized-masked-EEGNet"
    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        checkpoint = _read_checkpoint(meta["submission_dir"] / "weights.pt", meta["device"])
        model_kwargs = checkpoint.get("model_kwargs") if isinstance(checkpoint, dict) else None
        if model_kwargs:
            model_kwargs = {str(key): int(value) for key, value in dict(model_kwargs).items()}
            print(f"[Sealed-EEGNet] EEGNet kwargs: {model_kwargs}")
        model = NormMaskEEGNetImage(
            n_chans=meta["n_chans"],
            n_times=meta["n_times"],
            n_outputs=meta["n_outputs"],
            device=meta["device"],
            model_kwargs=model_kwargs,
        )
        model.center, training_names = _load_neuralbench_weights(
            model.net,
            checkpoint,
            meta["device"],
        )
        platform_names = meta.get("ch_names")
        if training_names is None:
            print("[Sealed-EEGNet] weights carry no training channel names; using native order")
        else:
            print(f"[Sealed-EEGNet] platform channels: {platform_names}")
            model.permutation = channel_permutation(platform_names, training_names)
        model.net.eval()
        return model
