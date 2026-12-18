# Deep Learning-Driven Video Compression

**Enhancing efficiency and quality for modern streaming and storage solutions.**
CSE681/617 Image Processing course project, Ain Shams University (Fall 2024).

This project compares three families of lossy compression on single frames (still images) from Flickr8k:

| Family | Methods | Learns from data? |
|---|---|---|
| Reference | JPEG (Pillow) | no |
| Classical | DCT, Wavelet (DWT), SVD | no |
| Machine learning | PCA, K-Means | yes |
| Deep learning | Convolutional autoencoder (MSE + SSIM loss) | yes |

Each method is scored on **quality** (PSNR, SSIM) and **rate** (bits per pixel, compression ratio), on the same test images.

## Project structure

```
├── configs/
│   ├── default.yaml          # full experiment: midterm settings + parameter sweeps
│   └── quick.yaml            # small smoke test
├── src/imgcompress/          # the library
│   ├── data.py               # list / sample / load / save images
│   ├── metrics.py            # PSNR, SSIM, bpp, compression ratio
│   ├── methods/
│   │   ├── base.py           # Compressor interface (fit / encode / decode / sizes)
│   │   ├── classical.py      # DCT, Wavelet, SVD, JPEG
│   │   ├── ml.py             # PCA, K-Means
│   │   └── dl.py             # CNN autoencoder (TensorFlow)
│   ├── evaluation.py         # run methods, build the results table
│   └── visualization.py      # sample grids, bar charts, rate-distortion curves
├── scripts/
│   ├── run_benchmark.py      # command-line entry point
│   └── make_report_assets.py # tables and figures for the report, from results/
├── report/                   # final report (LaTeX source, figures, generated tables, PDF)
├── notebooks/
│   ├── compression_walkthrough.ipynb   # step-by-step version of the experiment
│   └── legacy_midterm.ipynb            # original midterm notebook (kept for reference)
├── tests/                    # pytest suite (runs on synthetic images, no dataset needed)
└── results/                  # generated tables and figures (git-ignored)
```

## Setup

```bash
pip install -r requirements.txt        # or: pip install -e ".[dl,dev]"
```

Download Flickr8k (8,091 images) and point `data.image_dir` in `configs/*.yaml` at its image
folder (default: `../../Flickr8k/Images`, relative to the project). The folder is split with a
fixed seed (42) into 1,000 test images and a training pool, from which 2,000 training images
are sampled. The file lists are saved with the results (`split_train.txt`, `split_test.txt`).
The images belong to their Flickr owners and are not included in this repository.

## Usage

```bash
python scripts/run_benchmark.py --config configs/default.yaml     # full run
python scripts/run_benchmark.py --config configs/quick.yaml       # quick check
python scripts/run_benchmark.py --config configs/jpeg_sweep.yaml  # dense JPEG reference curve
python scripts/make_report_assets.py                              # report tables + figures
python scripts/run_benchmark.py --only dct svd                    # a subset of methods
python scripts/run_benchmark.py --skip cnn                        # without TensorFlow
python scripts/run_benchmark.py --synthetic                       # no dataset needed
pytest                                                            # tests
```

Outputs go to `results/<name>/`: `results.csv`, `results.json`, the config used, and `figures/`
(sample reconstructions, method comparison, bar charts, PSNR/SSIM vs. bpp curves).

From Python:

```python
from imgcompress import build, data, metrics
test = data.load_images(data.list_images("../../Flickr8k/Images")[:100])
codec = build("svd", k=40)
recon, sizes = codec.round_trip(test)
print(metrics.quality_report(test, recon), sum(sizes) / len(sizes), "bytes/image")
```

To add a new method, subclass `Compressor`, implement `encode` and `decode` (plus `fit` if it learns), and register it in `methods/__init__.py`.

## How rate and quality are measured

* **Payload size** is the number of bytes actually needed to rebuild each image (quantized coefficients, latent
  vector, packed cluster indices, ...), passed through zlib as a generic entropy coder. Shared side information
  (PCA basis, K-Means palette, decoder weights) is reported separately as `model_bytes`.
* **PSNR** is computed in float64. **SSIM** uses `skimage` with `data_range=255`.

## Changes since the midterm report

1. **PSNR bug fixed.** The old code subtracted `uint8` arrays, so the per-pixel error wrapped to `d² mod 256`.
   That capped MSE at 255 and set a PSNR floor of about 24 dB, which inflated every reported PSNR. This is why PCA,
   K-Means and CNN all showed about 28.5 dB despite very different SSIM. A regression test now covers this.
2. **Honest compression ratio.** The midterm measured "storage savings" by re-saving the *reconstructed* images as
   JPEG files. That measures how well JPEG compresses the output, not the method itself (K-Means even came out
   *larger*). Now the method's own payload is measured.
3. **CNN out-of-memory fixed.** A 1×1 bottleneck convolution before the Dense layer reduces it from ~41M to ~5M
   parameters. Training now adds a validation split, early stopping and a fixed seed, and the model is saved/loaded
   as separate encoder/decoder files (the old `load_model` relied on fragile layer indices and a hard-coded 200×200).
4. **Reproducibility.** Seeded sampling, PCA and K-Means (with explicit `n_init`), and the config is saved next to every result.
5. **JPEG reference and parameter sweeps**, which give rate-distortion curves instead of a single point per method.
6. **Code structure.** One installable package with a shared interface, config-driven experiments, a CLI and tests.
   The old notebook imported a `compression_techniques` package that did not exist; that is resolved too.
