"""Run every configured method on the same test set and collect comparable results."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import metrics
from .methods import FAMILY, Compressor, build


@dataclass
class MethodResult:
    compressor: Compressor
    row: dict[str, Any]
    reconstructions: np.ndarray = field(repr=False)


def evaluate(compressor: Compressor, test_images: np.ndarray,
             train_images: np.ndarray | None = None) -> MethodResult:
    """Fit (if needed), compress/decompress the test set and measure quality, rate and time."""
    t0 = time.perf_counter()
    if compressor.trainable:
        if train_images is None:
            raise ValueError(f"{compressor.label} needs training images.")
        compressor.fit(train_images)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    recon, sizes = compressor.round_trip(test_images)
    codec_s = time.perf_counter() - t0

    n, h, w = test_images.shape[:3]
    raw_bytes_per_image = h * w  # 8-bit grayscale
    mean_bytes = float(np.mean(sizes))
    row = {
        "method": compressor.name,
        "family": FAMILY.get(compressor.name, "other"),
        "label": compressor.label,
        **metrics.quality_report(test_images, recon),
        "bytes_per_image": mean_bytes,
        "bpp": metrics.bits_per_pixel(mean_bytes, h * w),
        "compression_ratio": metrics.compression_ratio(raw_bytes_per_image, mean_bytes),
        "space_saving_pct": 100.0 * (1 - mean_bytes / raw_bytes_per_image),
        "model_bytes": compressor.model_bytes(),
        "fit_seconds": fit_s,
        "ms_per_image": 1000.0 * codec_s / n,
    }
    return MethodResult(compressor, row, recon)


def run_benchmark(method_specs: list[dict[str, Any]], test_images: np.ndarray,
                  train_images: np.ndarray | None = None, verbose: bool = True) -> list[MethodResult]:
    """Evaluate a list of ``{"name": ..., "params": {...}}`` specs."""
    results = []
    for spec in method_specs:
        comp = build(spec["name"], **spec.get("params", {}))
        if verbose:
            print(f"[benchmark] {comp.label} ...", flush=True)
        res = evaluate(comp, test_images, train_images)
        if verbose:
            r = res.row
            print(f"            PSNR {r['psnr_mean']:.2f} dB | SSIM {r['ssim_mean']:.3f} | "
                  f"{r['bpp']:.3f} bpp | ratio {r['compression_ratio']:.1f}x", flush=True)
        results.append(res)
    return results


def results_table(results: list[MethodResult]) -> pd.DataFrame:
    return pd.DataFrame([r.row for r in results])


def save_results(results: list[MethodResult], out_dir: str | Path, config: dict | None = None) -> pd.DataFrame:
    """Write results.csv, results.json and (optionally) the config used, to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = results_table(results)
    df.to_csv(out / "results.csv", index=False)
    df.to_json(out / "results.json", orient="records", indent=2)
    if config is not None:
        (out / "config_used.json").write_text(json.dumps(config, indent=2))
    return df
