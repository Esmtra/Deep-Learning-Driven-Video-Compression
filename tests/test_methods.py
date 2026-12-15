import importlib.util

import numpy as np
import pytest

from imgcompress import build, data, metrics
from imgcompress.evaluation import evaluate, run_benchmark, results_table

TRAIN = data.synthetic_images(32, size=64, seed=0)
TEST = data.synthetic_images(4, size=64, seed=1)
RAW_BYTES = 64 * 64

CASES = [
    ("jpeg", {"quality": 50}),
    ("dct", {"threshold": 50}),
    ("wavelet", {"threshold": 50}),
    ("wavelet", {"wavelet": "db2", "level": 2, "threshold": 20}),
    ("svd", {"k": 10}),
    ("pca", {"n_components": 8}),
    ("kmeans", {"n_clusters": 4}),
]


@pytest.mark.parametrize("name,params", CASES)
def test_round_trip_shape_dtype_and_quality(name, params):
    comp = build(name, **params)
    if comp.trainable:
        comp.fit(TRAIN)
    recon, sizes = comp.round_trip(TEST)
    assert recon.shape == TEST.shape and recon.dtype == np.uint8
    assert all(0 < s < RAW_BYTES for s in sizes), "payload should be smaller than the raw image"
    assert metrics.quality_report(TEST, recon)["psnr_mean"] > 15


def test_more_svd_components_means_better_quality_and_bigger_payload():
    lo, hi = build("svd", k=2), build("svd", k=30)
    r_lo, s_lo = lo.round_trip(TEST)
    r_hi, s_hi = hi.round_trip(TEST)
    assert metrics.psnr(TEST[0], r_hi[0]) > metrics.psnr(TEST[0], r_lo[0])
    assert np.mean(s_hi) > np.mean(s_lo)


def test_dct_threshold_zero_is_nearly_lossless():
    recon, _ = build("dct", threshold=0).round_trip(TEST)
    assert metrics.psnr(TEST[0], recon[0]) > 45


def test_kmeans_payload_uses_packed_bits():
    comp = build("kmeans", n_clusters=4).fit(TRAIN)
    payload = comp.encode(TEST[0])
    assert payload["packed"].nbytes == 64 * 64 * 2 // 8   # 2 bits per pixel before zlib
    assert len(np.unique(comp.decode(payload, (64, 64)))) <= 4


def test_untrained_model_raises():
    with pytest.raises(RuntimeError):
        build("pca").encode(TEST[0])


def test_unknown_method():
    with pytest.raises(KeyError):
        build("nope")


def test_benchmark_table():
    res = run_benchmark([{"name": "svd", "params": {"k": 5}}, {"name": "pca", "params": {"n_components": 4}}],
                        TEST, TRAIN, verbose=False)
    df = results_table(res)
    assert list(df["method"]) == ["svd", "pca"]
    assert {"psnr_mean", "ssim_mean", "bpp", "compression_ratio", "model_bytes"} <= set(df.columns)


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="TensorFlow not installed")
def test_cnn_trains_and_round_trips(tmp_path):
    comp = build("cnn", latent_dim=16, epochs=1, batch_size=8, validation_split=0.0, verbose=0)
    res = evaluate(comp, TEST, TRAIN)
    assert res.reconstructions.shape == TEST.shape
    assert res.row["bytes_per_image"] < RAW_BYTES
    comp.save(tmp_path)
    again = build("cnn", latent_dim=16).load(tmp_path)
    np.testing.assert_array_equal(again.round_trip(TEST)[0], res.reconstructions)
