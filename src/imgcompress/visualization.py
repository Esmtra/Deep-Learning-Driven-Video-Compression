"""Figures for the report: sample grids, method comparisons, bar charts and rate-distortion curves."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FAMILY_COLORS = {"reference": "#7f7f7f", "classical": "#1f77b4", "ml": "#2ca02c", "dl": "#d62728"}


def _finish(fig, save_to: str | Path | None, show: bool):
    fig.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def show_grid(images: Sequence[np.ndarray], titles: Sequence[str] | None = None, cols: int = 3,
              save_to: str | Path | None = None, show: bool = True):
    """Show images in a grid (grayscale or RGB)."""
    n = len(images)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], cmap="gray" if images[i].ndim == 2 else None, vmin=0, vmax=255)
            ax.set_title(titles[i] if titles else f"Image {i + 1}", fontsize=9)
    return _finish(fig, save_to, show)


def compare_methods(original: np.ndarray, reconstructions: dict[str, np.ndarray],
                    indices: Sequence[int] = (0, 1, 2), save_to: str | Path | None = None, show: bool = True):
    """One row per sample image; first column is the original, then one column per method."""
    cols = ["original", *reconstructions]
    fig, axes = plt.subplots(len(indices), len(cols), figsize=(2.2 * len(cols), 2.2 * len(indices)),
                             squeeze=False)
    for r, idx in enumerate(indices):
        for c, name in enumerate(cols):
            img = original[idx] if name == "original" else reconstructions[name][idx]
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            if r == 0:
                ax.set_title(name, fontsize=8)
    return _finish(fig, save_to, show)


def plot_bars(df: pd.DataFrame, save_to: str | Path | None = None, show: bool = True):
    """Side-by-side bars of PSNR, SSIM and bits per pixel for each method."""
    colors = [FAMILY_COLORS.get(f, "#999999") for f in df["family"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (col, err, title) in zip(axes, [("psnr_mean", "psnr_std", "PSNR (dB) ↑"),
                                            ("ssim_mean", "ssim_std", "SSIM ↑"),
                                            ("bpp", None, "Bits per pixel ↓")]):
        ax.bar(df["label"], df[col], yerr=df[err] if err else None, color=colors, capsize=3)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=60, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    return _finish(fig, save_to, show)


def plot_rate_distortion(df: pd.DataFrame, metric: str = "psnr_mean", save_to: str | Path | None = None,
                         show: bool = True):
    """Quality vs. rate, one line per method (needs several settings per method to draw curves)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {"reference": "s", "classical": "o", "ml": "^", "dl": "*"}
    styles = {"reference": ":", "classical": "-", "ml": "--", "dl": "-"}
    cmap = plt.get_cmap("tab10")
    for i, (method, group) in enumerate(df.sort_values("bpp").groupby("method", sort=False)):
        fam = group["family"].iloc[0]
        ax.plot(group["bpp"], group[metric], marker=markers.get(fam, "o"), linestyle=styles.get(fam, "-"),
                markersize=10 if fam == "dl" else 6, label=f"{method} ({fam})", color=cmap(i % 10))
    ax.set_xscale("log")
    ax.set_xlabel("bits per pixel (log scale)")
    ax.set_ylabel({"psnr_mean": "PSNR (dB)", "ssim_mean": "SSIM"}.get(metric, metric))
    ax.set_title("Rate-distortion")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    return _finish(fig, save_to, show)
