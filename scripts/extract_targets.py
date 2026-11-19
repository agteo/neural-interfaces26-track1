"""Extract alternative DINOv2-giant targets with the platform's own extractor (neuralset HuggingFaceImage).

The platform target is facebook/dinov2-giant, ``layers=0.6667`` (one hidden state at 2/3 depth),
``token_aggregation=mean``, ``layer_aggregation=mean``, ``processor_kwargs={"do_rescale": False}``
(see any run's config.yaml, ``target:``). This script reuses that extractor class, so a variant
differs from the gallery only in what it changes:

  --blur-sigma s  : Gaussian-blur each image (sigma in pixels of the original image) before embedding
  --layers f      : a different depth fraction (e.g. 0.4 for a shallower layer)
  --check N       : with no variant, embed the first N images and compare with the gallery NPZ

Output NPZ has the same layout as results/gallery/xu2025-dinov2-gallery.npz (gallery, gallery_paths).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[1]
GALLERY = REPO / "results" / "gallery" / "xu2025-dinov2-gallery.npz"


class _Event:
    def __init__(self, path: str, sigma: float):
        self.path, self.sigma = path, sigma

    def read(self):
        image = Image.open(self.path).convert("RGB")
        if self.sigma > 0:
            image = image.filter(ImageFilter.GaussianBlur(radius=self.sigma))
        return image

    def __repr__(self) -> str:
        return f"_Event({self.path}, sigma={self.sigma})"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--blur-sigma", type=float, default=0.0)
    p.add_argument("--layers", type=float, default=0.6667)
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dtype", default=None, help="e.g. float16 for speed (platform targets use the default fp32)")
    p.add_argument("--output", type=Path)
    a = p.parse_args()

    from neuralset.extractors.image import HuggingFaceImage

    extractor = HuggingFaceImage(
        model_name="facebook/dinov2-giant",
        hf_config={"model_cls_name": "AutoModel", "processor_cls_name": "AutoProcessor",
                   "model_kwargs": None, "processor_kwargs": {"do_rescale": False}},
        device="cuda", dtype=a.dtype, pretrained=True, layers=a.layers, layer_aggregation="mean",
        token_aggregation="mean", batch_size=a.batch_size,
    )
    gallery = np.load(GALLERY, allow_pickle=False)
    paths = gallery["gallery_paths"]
    n = a.check or len(paths)
    events = [_Event(str(path), a.blur_sigma) for path in paths[:n]]
    latents = np.stack(list(extractor._iter_image_latents(events, aggregate_layers=True))).astype(np.float32)
    latents = latents.reshape(len(events), -1)

    if a.check:
        ref = gallery["gallery"][:n].astype(np.float32)
        cos = (latents * ref).sum(1) / np.linalg.norm(latents, axis=1) / np.linalg.norm(ref, axis=1)
        print(json.dumps({"check": n, "dtype": a.dtype, "layers": a.layers, "sigma": a.blur_sigma, "shape": list(latents.shape),
                          "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
                          "max_abs_diff": float(np.abs(latents - ref).max())}))
        return
    if a.output is None:
        raise SystemExit("--output is required for a full extraction")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, gallery=latents, gallery_paths=paths)
    print(json.dumps({"output": str(a.output), "layers": a.layers, "sigma": a.blur_sigma, "shape": list(latents.shape)}))


if __name__ == "__main__":
    main()
