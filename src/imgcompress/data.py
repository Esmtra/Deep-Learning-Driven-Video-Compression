"""Dataset loading: find image files, sample them reproducibly, load them as arrays.

Every compressor in this project works on a batch of grayscale images stored as a
``uint8`` array of shape ``(N, H, W)``. This module is the only place that turns
files on disk into that format.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(root: str | os.PathLike) -> list[Path]:
    """Return every image file under ``root`` (recursively), sorted for reproducibility."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def sample_paths(paths: Sequence[Path], n: int | None, seed: int = 0) -> list[Path]:
    """Pick ``n`` paths at random (all of them if ``n`` is None), using a fixed seed."""
    paths = list(paths)
    if n is None or n >= len(paths):
        if n is not None and n > len(paths):
            raise ValueError(f"Requested {n} images but only {len(paths)} are available.")
        return paths
    return random.Random(seed).sample(paths, n)


def train_test_split(paths: Sequence[Path], n_test: int, seed: int = 0) -> tuple[list[Path], list[Path]]:
    """Deterministic, disjoint split of a single image folder into (train, test) path lists."""
    paths = sorted(paths)
    if n_test >= len(paths):
        raise ValueError(f"n_test={n_test} leaves no training images (only {len(paths)} found).")
    shuffled = random.Random(seed).sample(paths, len(paths))
    return sorted(shuffled[n_test:]), sorted(shuffled[:n_test])


def load_image(path: str | os.PathLike, size: tuple[int, int], grayscale: bool = True) -> np.ndarray:
    """Load one image, resize it to ``size`` = (width, height) and return a uint8 array."""
    with Image.open(path) as img:
        img = img.convert("L" if grayscale else "RGB")
        img = img.resize(size, Image.BICUBIC)
        return np.asarray(img, dtype=np.uint8)


def load_images(paths: Iterable[str | os.PathLike], size: tuple[int, int] = (200, 200),
                grayscale: bool = True) -> np.ndarray:
    """Load many images into one ``(N, H, W)`` (or ``(N, H, W, 3)``) uint8 array.

    Unreadable files are skipped with a warning instead of stopping the whole run.
    """
    arrays = []
    for path in paths:
        try:
            arrays.append(load_image(path, size, grayscale))
        except (OSError, ValueError) as exc:
            print(f"[data] skipping {path}: {exc}")
    if not arrays:
        raise ValueError("No images could be loaded.")
    return np.stack(arrays)


def load_split(root: str | os.PathLike, n: int | None, size: tuple[int, int] = (200, 200),
               seed: int = 0, grayscale: bool = True) -> np.ndarray:
    """Convenience: list, sample and load a dataset split in one call."""
    return load_images(sample_paths(list_images(root), n, seed), size, grayscale)


def save_images(images: np.ndarray, out_dir: str | os.PathLike, fmt: str = "png") -> None:
    """Write a batch of images to ``out_dir`` as image_0001.png, image_0002.png, ..."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images, start=1):
        Image.fromarray(np.asarray(img, dtype=np.uint8)).save(out_dir / f"image_{i:04d}.{fmt}")


def synthetic_images(n: int = 8, size: int = 64, seed: int = 0) -> np.ndarray:
    """Smooth random test images (gradients + shapes + noise), for tests and demos without the dataset."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    images = []
    for _ in range(n):
        a, b, c = rng.uniform(-1, 1, 3)
        img = 128 + 60 * (a * xx + b * yy) + 40 * np.sin(2 * np.pi * (c * 3) * xx)
        cx, cy, r = rng.uniform(0.2, 0.8, 2).tolist() + [rng.uniform(0.1, 0.25)]
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2] += rng.uniform(-80, 80)
        img += rng.normal(0, 4, img.shape)
        images.append(np.clip(img, 0, 255).astype(np.uint8))
    return np.stack(images)
