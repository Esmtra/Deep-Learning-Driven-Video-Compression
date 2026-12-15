"""All compression methods, and a registry to build them by name from a config file."""
from __future__ import annotations

from typing import Any

from .base import Compressor
from .classical import DCTCompressor, JPEGCompressor, SVDCompressor, WaveletCompressor
from .ml import KMeansCompressor, PCACompressor

REGISTRY: dict[str, type[Compressor]] = {
    "jpeg": JPEGCompressor,
    "dct": DCTCompressor,
    "wavelet": WaveletCompressor,
    "svd": SVDCompressor,
    "pca": PCACompressor,
    "kmeans": KMeansCompressor,
}

FAMILY = {"jpeg": "reference", "dct": "classical", "wavelet": "classical", "svd": "classical",
          "pca": "ml", "kmeans": "ml", "cnn": "dl"}


def build(name: str, **params: Any) -> Compressor:
    """Create a compressor from its short name, e.g. ``build("svd", k=40)``."""
    if name == "cnn":  # imported here so TensorFlow is only needed when the CNN is used
        from .dl import CNNCompressor
        return CNNCompressor(**params)
    if name not in REGISTRY:
        raise KeyError(f"Unknown method '{name}'. Choose from: {sorted([*REGISTRY, 'cnn'])}")
    return REGISTRY[name](**params)


__all__ = ["Compressor", "build", "REGISTRY", "FAMILY", "DCTCompressor", "WaveletCompressor",
           "SVDCompressor", "JPEGCompressor", "PCACompressor", "KMeansCompressor"]
