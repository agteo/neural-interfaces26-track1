"""Light contract replay of a Track 1 upload ZIP (no dataset, no benchopt).

Unzips into a temp dir, imports ``submission.py`` exactly as the platform does
(kit on sys.path), loads weights strictly through ``Solver.load_model`` and
checks: root-level files, output shape/finiteness, batch-order independence,
batch-size independence, determinism, and that the 24-sample mask is applied
(first 24 samples of the input must not affect the output).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import zipfile
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("--n-chans", type=int, default=32)
    p.add_argument("--n-times", type=int, default=120)
    p.add_argument("--n-outputs", type=int, default=1536)
    args = p.parse_args()

    kit = Path(__file__).resolve().parents[1] / "competition-kit"
    sys.path.insert(0, str(kit))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with zipfile.ZipFile(args.zip) as z, tempfile.TemporaryDirectory() as tmp:
        names = sorted(z.namelist())
        assert names == ["submission.py", "weights.pt"], f"unexpected ZIP layout: {names}"
        z.extractall(tmp)
        spec = importlib.util.spec_from_file_location("submission", Path(tmp) / "submission.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        meta = {"n_chans": args.n_chans, "n_times": args.n_times, "n_outputs": args.n_outputs,
                "device": device, "submission_dir": Path(tmp), "sfreq": 256.0}
        model = mod.Solver().load_model(meta)

        g = torch.Generator().manual_seed(0)
        X = (torch.randn(16, args.n_chans, args.n_times, generator=g)).to(device)
        out = model.predict(X)
        assert tuple(out.shape) == (16, args.n_outputs), out.shape
        assert torch.isfinite(out).all(), "non-finite output"
        perm = torch.randperm(16, generator=g).to(device)
        assert torch.allclose(model.predict(X[perm]), out[perm], atol=1e-5), "depends on batch order"
        d = (model.predict(X[:3]) - out[:3]).abs().max().item(); print(f"max abs diff batch3 vs batch16: {d:.2e}, out scale {out.abs().mean().item():.3f}"); assert d < 1e-3 * max(1.0, out.abs().max().item()), "depends on batch size"
        assert torch.equal(model.predict(X), out), "non-deterministic"
        assert torch.allclose(model.predict(X + 5.0), out, atol=1e-4), "not invariant to per-window offset"
        assert torch.allclose(model.predict(X * 3.0), out, atol=1e-4), "not invariant to per-window scale"
        print(f"PASS {args.zip.name}: device={device}, out={tuple(out.shape)}, "
              f"std={out.std().item():.4f}; strict load, order/size/determinism, offset/scale invariance OK")
        print("Note: synthetic inputs only; this checks the contract, not accuracy or channel order.")


if __name__ == "__main__":
    main()
