import numpy as np
import pytest

from imgcompress import metrics


def test_psnr_identical_images_is_capped():
    img = np.full((16, 16), 100, np.uint8)
    assert metrics.psnr(img, img) == metrics.PSNR_CAP


def test_psnr_does_not_overflow_on_uint8():
    """Regression test for the midterm bug: uint8 subtraction wrapped around."""
    a = np.zeros((10, 10), np.uint8)
    b = np.full((10, 10), 100, np.uint8)   # error of 100 at every pixel -> MSE = 10000
    assert metrics.mse(a, b) == pytest.approx(10000)
    assert metrics.psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / 10000))  # ~8.13 dB
    # the old formula gives (0 - 100) mod 256 = 156, 156**2 mod 256 = 16 -> ~36 dB
    assert np.mean((a - b) ** 2) == 16


def test_ssim_range_and_identity():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (32, 32), dtype=np.uint8)
    noisy = np.clip(a.astype(int) + rng.integers(-40, 41, a.shape), 0, 255).astype(np.uint8)
    assert metrics.ssim(a, a) == pytest.approx(1.0)
    assert 0 < metrics.ssim(a, noisy) < 1


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.psnr(np.zeros((4, 4)), np.zeros((4, 5)))


def test_rate_helpers():
    assert metrics.bits_per_pixel(100, 800) == 1.0
    assert metrics.compression_ratio(1000, 100) == 10.0
