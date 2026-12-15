"""Common interface shared by every compression method.

A compressor turns one grayscale image into a *payload* (a dict of small numpy
arrays: exactly what would be stored or sent) and turns a payload back into an
image. Measuring the payload, instead of re-saving the reconstruction as a JPEG,
gives an honest compression ratio that can be compared across methods.

Some methods also need *side information* shared by all images (the PCA basis,
the K-Means codebook, the decoder weights). That is reported separately by
``model_bytes()`` so that per-image rate and one-off model cost are not mixed up.
"""
from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

Payload = dict[str, np.ndarray]


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Round and clip a float reconstruction to a valid 8-bit image."""
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


class Compressor(ABC):
    """Base class. Subclasses implement ``encode`` and ``decode`` (and ``fit`` if trainable)."""

    name: str = "base"
    trainable: bool = False
    #: if True the payload arrays are passed through zlib (a generic lossless entropy
    #: coder) before measuring their size; formats that are already entropy coded
    #: (e.g. JPEG bytes) set this to False.
    entropy_code: bool = True

    def __init__(self, **params: Any):
        self.params = params

    # ----- training ---------------------------------------------------------------
    def fit(self, train_images: np.ndarray) -> "Compressor":
        """Learn from training images. Non-trainable methods ignore this."""
        return self

    # ----- per-image codec --------------------------------------------------------
    @abstractmethod
    def encode(self, image: np.ndarray) -> Payload:
        """Compress one ``(H, W)`` uint8 image into a payload."""

    @abstractmethod
    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        """Rebuild a ``(H, W)`` uint8 image from its payload."""

    # ----- batch helpers (methods such as the CNN override these for speed) -------
    def encode_batch(self, images: np.ndarray) -> list[Payload]:
        return [self.encode(img) for img in images]

    def decode_batch(self, payloads: list[Payload], shape: tuple[int, int]) -> np.ndarray:
        return np.stack([self.decode(p, shape) for p in payloads])

    # ----- size accounting --------------------------------------------------------
    def payload_bytes(self, payload: Payload) -> int:
        raw = b"".join(np.ascontiguousarray(a).tobytes() for a in payload.values())
        return len(zlib.compress(raw, 9)) if self.entropy_code else len(raw)

    def model_bytes(self) -> int:
        """Size of shared side information (basis, codebook, network weights)."""
        return 0

    # ----- convenience ------------------------------------------------------------
    def round_trip(self, images: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """Encode then decode a batch; return reconstructions and per-image payload sizes."""
        payloads = self.encode_batch(images)
        sizes = [self.payload_bytes(p) for p in payloads]
        return self.decode_batch(payloads, images.shape[1:3]), sizes

    @property
    def label(self) -> str:
        """Human-readable name including parameters, e.g. ``svd(k=40)``."""
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({args})" if args else self.name

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.label}>"
