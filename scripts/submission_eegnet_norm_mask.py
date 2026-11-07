"""Submission entry point for the audited Sealed-EEGNet EEGNet checkpoint.

This file is intentionally self-contained because Codabench receives it inside
the submission ZIP.  It reproduces Sealed-EEGNet's inference contract exactly:
per-window, per-channel temporal standardization (population standard
deviation, floor 1e-4), followed by a leading 24-sample zero mask.  If the
weights file carries a ``center_vector`` (a fixed 1536-dimensional vector
derived from training-image targets only), the L2-normalized prediction has
that vector subtracted before it is returned: a stateless output centering
that removes the shared mean direction of the embedding space so cosine
ranking against a large gallery is not dominated by hub images.
"""

import torch
from braindecode.models import EEGNet

from benchmark_utils.base_solver import CompetSolver


EXPECTED_TIME_SAMPLES = 120
MASKED_SAMPLES = 24
STD_FLOOR = 1e-4


def _load_neuralbench_weights(module, path, device):
    """Load the EEGNet weights (and optional center vector) from a checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    center = checkpoint.get("center_vector") if isinstance(checkpoint, dict) else None
    if center is not None:
        center = torch.as_tensor(center, dtype=torch.float32, device=device).reshape(-1)
        if center.numel() != getattr(module, "n_outputs", center.numel()):
            raise RuntimeError("center_vector does not match the model output width")
        if not torch.isfinite(center).all():
            raise RuntimeError("center_vector is not finite")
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
    return center


class NormMaskEEGNetImage:
    def __init__(self, n_chans, n_times, n_outputs, device):
        if n_times != EXPECTED_TIME_SAMPLES:
            raise ValueError(
                f"Sealed-EEGNet requires {EXPECTED_TIME_SAMPLES} time samples, got {n_times}"
            )
        self.device = device
        self.center = None
        self.net = EEGNet(
            n_chans=n_chans,
            n_times=n_times,
            n_outputs=n_outputs,
        ).to(device)

    @torch.inference_mode()
    def predict(self, X):
        X = X.to(self.device, dtype=torch.float32)
        if X.ndim != 3 or X.shape[-1] != EXPECTED_TIME_SAMPLES:
            raise ValueError(
                "Expected EEG shaped (batch, channels, 120), got "
                f"{tuple(X.shape)}"
            )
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
        model = NormMaskEEGNetImage(
            n_chans=meta["n_chans"],
            n_times=meta["n_times"],
            n_outputs=meta["n_outputs"],
            device=meta["device"],
        )
        model.center = _load_neuralbench_weights(
            model.net,
            meta["submission_dir"] / "weights.pt",
            meta["device"],
        )
        model.net.eval()
        return model
