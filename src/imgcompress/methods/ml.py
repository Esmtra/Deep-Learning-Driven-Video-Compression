"""Classical machine-learning codecs: PCA (learned linear basis) and K-Means (learned palette)."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .base import Compressor, Payload, to_uint8


class PCACompressor(Compressor):
    """Project each flattened image onto ``n_components`` principal components learned from training images.

    Each image is stored as ``n_components`` float32 coefficients. The basis
    (``n_components x H*W``) plus the mean image is shared side information.
    """

    name = "pca"
    trainable = True

    def __init__(self, n_components: int = 30, seed: int = 0):
        super().__init__(n_components=n_components)
        self.n_components, self.seed = n_components, seed
        self.model: PCA | None = None

    def fit(self, train_images: np.ndarray) -> "PCACompressor":
        flat = train_images.reshape(len(train_images), -1).astype(np.float32)
        k = min(self.n_components, *flat.shape)
        if k < self.n_components:
            print(f"[pca] only {len(flat)} training images: using {k} components instead of {self.n_components}")
        self.model = PCA(n_components=k, svd_solver="randomized", random_state=self.seed)
        self.model.fit(flat)
        return self

    def _check(self) -> PCA:
        if self.model is None:
            raise RuntimeError("PCACompressor must be fit() before use.")
        return self.model

    def encode(self, image: np.ndarray) -> Payload:
        coeffs = self._check().transform(image.reshape(1, -1).astype(np.float32))
        return {"coeffs": coeffs[0].astype(np.float32)}

    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        rec = self._check().inverse_transform(payload["coeffs"].reshape(1, -1))
        return to_uint8(rec.reshape(shape))

    def model_bytes(self) -> int:
        m = self._check()
        return (m.components_.size + m.mean_.size) * 4


class KMeansCompressor(Compressor):
    """Scalar colour quantisation: cluster pixel intensities into ``n_clusters`` grey levels.

    Each pixel is stored as a cluster index using ``ceil(log2(n_clusters))`` bits; the
    small codebook of grey levels is side information. The model is fit on a random
    subsample of training pixels, which gives the same centroids as fitting on all
    pixels but in a fraction of the time.
    """

    name = "kmeans"
    trainable = True

    def __init__(self, n_clusters: int = 4, max_train_pixels: int = 200_000, seed: int = 0):
        super().__init__(n_clusters=n_clusters)
        if not 2 <= n_clusters <= 256:
            raise ValueError("n_clusters must be between 2 and 256.")
        self.n_clusters, self.max_train_pixels, self.seed = n_clusters, max_train_pixels, seed
        self.bits = int(np.ceil(np.log2(n_clusters)))
        self.centers: np.ndarray | None = None

    def fit(self, train_images: np.ndarray) -> "KMeansCompressor":
        pixels = train_images.reshape(-1, 1).astype(np.float32)
        rng = np.random.default_rng(self.seed)
        if len(pixels) > self.max_train_pixels:
            pixels = pixels[rng.choice(len(pixels), self.max_train_pixels, replace=False)]
        km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.seed).fit(pixels)
        self.centers = np.sort(km.cluster_centers_.ravel())  # sorted grey levels
        return self

    def _check(self) -> np.ndarray:
        if self.centers is None:
            raise RuntimeError("KMeansCompressor must be fit() before use.")
        return self.centers

    def encode(self, image: np.ndarray) -> Payload:
        centers = self._check()
        # nearest centre for each pixel (1-D, so a simple distance argmin is exact)
        labels = np.abs(image.reshape(-1, 1).astype(np.float32) - centers[None, :]).argmin(axis=1)
        bits = np.unpackbits(labels.astype(np.uint8)[:, None], axis=1)[:, 8 - self.bits:]
        return {"packed": np.packbits(bits.ravel())}

    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        centers = self._check()
        n = shape[0] * shape[1]
        bits = np.unpackbits(payload["packed"])[: n * self.bits].reshape(n, self.bits)
        labels = (bits * (1 << np.arange(self.bits - 1, -1, -1))).sum(axis=1)
        return to_uint8(centers[labels].reshape(shape))

    def model_bytes(self) -> int:
        return self._check().size * 4
