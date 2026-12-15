"""Quality and rate metrics.

Quality (distortion): PSNR and SSIM between original and reconstructed images.
Rate (size): bits per pixel (bpp) and compression ratio of the *encoded payload*,
i.e. what you would actually store or transmit, not the size of re-saved JPEG files.

Note on PSNR: the midterm code computed ``(original - compressed) ** 2`` directly on
uint8 arrays. In uint8 the difference wraps around modulo 256 and the square wraps
again, so every per-pixel error became ``d**2 mod 256``. That caps MSE at 255 and
PSNR at a floor of ~24 dB, which inflated all reported PSNR values (worst for the
low-quality methods). Here the images are always cast to float64 first.
"""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

MAX_PIXEL = 255.0
PSNR_CAP = 100.0  # value returned for identical images (MSE == 0)


def _as_float(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, dtype=np.float64)


def mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    if original.shape != reconstructed.shape:
        raise ValueError(f"Shape mismatch: {original.shape} vs {reconstructed.shape}")
    return float(np.mean((_as_float(original) - _as_float(reconstructed)) ** 2))


def psnr(original: np.ndarray, reconstructed: np.ndarray, max_pixel: float = MAX_PIXEL) -> float:
    """Peak signal-to-noise ratio in dB (images on a 0..max_pixel scale)."""
    err = mse(original, reconstructed)
    if err == 0:
        return PSNR_CAP
    return float(10 * np.log10(max_pixel ** 2 / err))


def ssim(original: np.ndarray, reconstructed: np.ndarray, max_pixel: float = MAX_PIXEL) -> float:
    """Structural similarity index (1.0 = identical). Works for 2-D grayscale images."""
    if original.shape != reconstructed.shape:
        raise ValueError(f"Shape mismatch: {original.shape} vs {reconstructed.shape}")
    return float(structural_similarity(_as_float(original), _as_float(reconstructed),
                                       data_range=max_pixel))


def quality_report(originals: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    """Mean and standard deviation of PSNR and SSIM over a batch of image pairs."""
    if len(originals) != len(reconstructed):
        raise ValueError("Original and reconstructed batches must have the same length.")
    p = np.array([psnr(o, r) for o, r in zip(originals, reconstructed)])
    s = np.array([ssim(o, r) for o, r in zip(originals, reconstructed)])
    return {
        "psnr_mean": float(p.mean()), "psnr_std": float(p.std()),
        "ssim_mean": float(s.mean()), "ssim_std": float(s.std()),
    }


def bits_per_pixel(payload_bytes: int, num_pixels: int) -> float:
    return 8.0 * payload_bytes / num_pixels


def compression_ratio(raw_bytes: int, payload_bytes: int) -> float:
    """raw size / compressed size (e.g. 10.0 means the payload is 10x smaller)."""
    return raw_bytes / payload_bytes if payload_bytes else float("inf")
