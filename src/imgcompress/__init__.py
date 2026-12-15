"""imgcompress: compare classical, machine-learning and deep-learning image compression.

Layout:
    data.py           load / sample / save images
    metrics.py        PSNR, SSIM, bits per pixel, compression ratio
    methods/          one class per codec, all sharing the Compressor interface
    evaluation.py     run methods on a test set and collect a results table
    visualization.py  figures for the report
"""
from . import data, metrics
from .methods import build

__version__ = "1.0.0"
__all__ = ["data", "metrics", "build"]
