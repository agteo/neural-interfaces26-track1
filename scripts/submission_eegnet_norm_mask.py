"""Submission entry point for the audited Sealed-EEGNet EEGNet checkpoint.

This file is intentionally self-contained because Codabench receives it inside
the submission ZIP.  It reproduces Sealed-EEGNet's inference contract exactly:
per-window, per-channel temporal standardization (population standard
deviation, floor 1e-4), followed by a leading 24-sample zero mask.
"""

import torch
from braindecode.models import EEGNet

from benchmark_utils.base_solver import CompetSolver


EXPECTED_TIME_SAMPLES = 120
MASKED_SAMPLES = 24
STD_FLOOR = 1e-4


def _load_neuralbench_weights(module, path, device):
    """Load only the EEGNet weights from a Lightning or plain checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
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


class NormMaskEEGNetImage:
    def __init__(self, n_chans, n_times, n_outputs, device):
        if n_times != EXPECTED_TIME_SAMPLES:
            raise ValueError(
                f"Sealed-EEGNet requires {EXPECTED_TIME_SAMPLES} time samples, got {n_times}"
            )
        self.device = device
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
        return self.net(X)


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
        _load_neuralbench_weights(
            model.net,
            meta["submission_dir"] / "weights.pt",
            meta["device"],
        )
        model.net.eval()
        return model
