"""Classical (non-learned) transform codecs: DCT, wavelet, SVD, plus a JPEG reference.

Defaults reproduce the midterm settings (whole-image DCT and 1-level Haar wavelet
with a hard threshold of 50, SVD with k=40) so results stay comparable.
"""
from __future__ import annotations

import io

import numpy as np
import pywt
from PIL import Image
from scipy.fft import dctn, idctn

from .base import Compressor, Payload, to_uint8


def _quantize(coeffs: np.ndarray, threshold: float, step: float) -> np.ndarray:
    """Hard-threshold small coefficients to zero, then round to integer multiples of ``step``."""
    kept = np.where(np.abs(coeffs) < threshold, 0.0, coeffs)
    return np.rint(kept / step).astype(np.int32)


class DCTCompressor(Compressor):
    """2-D DCT of the whole image; coefficients with ``|c| < threshold`` are dropped.

    Args:
        threshold: magnitude below which a coefficient is set to zero (higher = smaller, blurrier).
        step: quantization step for the kept coefficients (1.0 = round to integers).
    """

    name = "dct"

    def __init__(self, threshold: float = 50.0, step: float = 1.0):
        super().__init__(threshold=threshold, **({} if step == 1.0 else {"step": step}))
        self.threshold, self.step = threshold, step

    def encode(self, image: np.ndarray) -> Payload:
        coeffs = dctn(image.astype(np.float64), norm="ortho")
        return {"q": _quantize(coeffs, self.threshold, self.step)}

    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        return to_uint8(idctn(payload["q"] * self.step, norm="ortho"))


class WaveletCompressor(Compressor):
    """Multi-level 2-D discrete wavelet transform; small *detail* coefficients are dropped.

    The approximation (LL) band is always kept; only the high-frequency bands are thresholded.

    Args:
        wavelet: any PyWavelets name ('haar', 'db2', 'bior4.4', ...).
        level: number of decomposition levels (the midterm used 1).
        threshold: magnitude below which a detail coefficient is set to zero.
        step: quantization step for the kept coefficients.
    """

    name = "wavelet"

    def __init__(self, wavelet: str = "haar", level: int = 1, threshold: float = 50.0, step: float = 1.0):
        super().__init__(wavelet=wavelet, level=level, threshold=threshold,
                         **({} if step == 1.0 else {"step": step}))
        self.wavelet, self.level, self.threshold, self.step = wavelet, level, threshold, step
        self._slices: dict[tuple[int, int], list] = {}

    def _layout(self, shape: tuple[int, int]) -> list:
        """Band layout of the packed coefficient array; depends only on the image shape."""
        if shape not in self._slices:
            dummy = pywt.wavedec2(np.zeros(shape), self.wavelet, level=self.level)
            self._slices[shape] = pywt.coeffs_to_array(dummy)[1]
        return self._slices[shape]

    def encode(self, image: np.ndarray) -> Payload:
        coeffs = pywt.wavedec2(image.astype(np.float64), self.wavelet, level=self.level)
        arr, _ = pywt.coeffs_to_array(coeffs)
        approx = self._layout(image.shape)[0]          # the LL band is never thresholded
        q = _quantize(arr, self.threshold, self.step)
        q[approx] = np.rint(arr[approx] / self.step).astype(np.int32)
        return {"q": q}

    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        coeffs = pywt.array_to_coeffs(payload["q"] * self.step, self._layout(tuple(shape)),
                                      output_format="wavedec2")
        rec = pywt.waverec2(coeffs, self.wavelet)
        return to_uint8(rec[: shape[0], : shape[1]])


class SVDCompressor(Compressor):
    """Keep the ``k`` largest singular values/vectors of the image matrix.

    Storage per image is ``k * (H + W + 1)`` numbers (stored as float16).
    """

    name = "svd"

    def __init__(self, k: int = 40):
        super().__init__(k=k)
        self.k = k

    def encode(self, image: np.ndarray) -> Payload:
        u, s, vt = np.linalg.svd(image.astype(np.float64), full_matrices=False)
        k = min(self.k, len(s))
        return {"u": u[:, :k].astype(np.float16), "s": s[:k].astype(np.float32),
                "vt": vt[:k].astype(np.float16)}

    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        u, s, vt = (payload[x].astype(np.float64) for x in ("u", "s", "vt"))
        return to_uint8((u * s) @ vt)


class JPEGCompressor(Compressor):
    """Standard JPEG (via Pillow), used as a real-world reference point."""

    name = "jpeg"
    entropy_code = False  # JPEG output is already entropy coded

    def __init__(self, quality: int = 75):
        super().__init__(quality=quality)
        self.quality = quality

    def encode(self, image: np.ndarray) -> Payload:
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=self.quality)
        return {"bytes": np.frombuffer(buf.getvalue(), dtype=np.uint8)}

    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        with Image.open(io.BytesIO(payload["bytes"].tobytes())) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)
