"""Deep-learning codec: a convolutional autoencoder trained with an MSE + SSIM loss.

Encoder: 3 x (Conv -> LeakyReLU -> BatchNorm -> MaxPool), a 1x1 "bottleneck" conv,
then a Dense layer to a ``latent_dim`` vector. Decoder mirrors it with transposed
convolutions and upsampling. Each image is stored as its latent vector in float16.

Compared with the midterm model, the 1x1 bottleneck conv shrinks the feature map
from 128 to ``bottleneck_channels`` channels before the Dense layer. With 200x200
inputs that cuts the Dense layer from ~41M to ~5M parameters, which is what caused
the out-of-memory error during training.

TensorFlow is imported lazily so the classical and ML methods work without it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Compressor, Payload


def _tf():
    import tensorflow as tf  # noqa: WPS433 (lazy import on purpose)
    return tf


def mse_ssim_loss(ssim_weight: float = 0.5):
    """Loss = MSE + ssim_weight * (1 - SSIM), on images scaled to [0, 1]."""
    tf = _tf()

    def loss(y_true, y_pred):
        mse = tf.reduce_mean(tf.square(y_true - y_pred))
        ssim = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
        return mse + ssim_weight * (1.0 - ssim)

    return loss


def build_autoencoder(input_shape: tuple[int, int, int], latent_dim: int = 512,
                      filters: tuple[int, ...] = (32, 64, 128), bottleneck_channels: int = 16):
    """Return ``(encoder, decoder, autoencoder)`` Keras models."""
    tf = _tf()
    layers, models = tf.keras.layers, tf.keras.models
    h, w, c = input_shape
    factor = 2 ** len(filters)
    if h % factor or w % factor:
        raise ValueError(f"Image height/width must be divisible by {factor}; got {h}x{w}.")

    def conv_block(x, n, conv):
        x = conv(n, 3, padding="same")(x)
        x = layers.LeakyReLU(0.1)(x)
        return layers.BatchNormalization()(x)

    # ---- encoder ----
    inp = layers.Input(shape=input_shape, name="image")
    x = inp
    for n in filters:
        x = conv_block(x, n, layers.Conv2D)
        x = layers.MaxPooling2D(2, padding="same")(x)
    x = layers.Conv2D(bottleneck_channels, 1, activation="relu")(x)
    latent = layers.Dense(latent_dim, activation="relu", name="latent")(layers.Flatten()(x))
    encoder = models.Model(inp, latent, name="encoder")

    # ---- decoder ----
    lat_in = layers.Input(shape=(latent_dim,), name="latent_in")
    gh, gw = h // factor, w // factor
    x = layers.Dense(gh * gw * bottleneck_channels, activation="relu")(lat_in)
    x = layers.Reshape((gh, gw, bottleneck_channels))(x)
    for n in reversed(filters):
        x = conv_block(x, n, layers.Conv2DTranspose)
        x = layers.UpSampling2D(2)(x)
    out = layers.Conv2DTranspose(c, 3, activation="sigmoid", padding="same", name="reconstruction")(x)
    decoder = models.Model(lat_in, out, name="decoder")

    autoencoder = models.Model(inp, decoder(encoder(inp)), name="autoencoder")
    return encoder, decoder, autoencoder


class CNNCompressor(Compressor):
    """Convolutional autoencoder codec.

    Args:
        latent_dim: length of the stored latent vector (smaller = more compression).
        epochs, batch_size, learning_rate: training settings.
        ssim_weight: weight of the (1 - SSIM) term in the loss.
        bottleneck_channels: channels of the 1x1 conv before the Dense layer.
        validation_split: fraction of training images held out to monitor overfitting.
        seed: random seed for reproducible weights.
    """

    name = "cnn"
    trainable = True

    def __init__(self, latent_dim: int = 512, epochs: int = 20, batch_size: int = 16,
                 learning_rate: float = 1e-3, ssim_weight: float = 0.5, bottleneck_channels: int = 16,
                 validation_split: float = 0.1, seed: int = 0, verbose: int = 1):
        super().__init__(latent_dim=latent_dim, **({} if ssim_weight == 0.5 else {"ssim_weight": ssim_weight}))
        self.cfg = dict(latent_dim=latent_dim, epochs=epochs, batch_size=batch_size,
                        learning_rate=learning_rate, ssim_weight=ssim_weight,
                        bottleneck_channels=bottleneck_channels, validation_split=validation_split,
                        seed=seed, verbose=verbose)
        self.encoder = self.decoder = self.autoencoder = None
        self.history: dict[str, list[float]] = {}

    # ----- helpers ----------------------------------------------------------------
    @staticmethod
    def _to_tensor(images: np.ndarray) -> np.ndarray:
        x = images.astype(np.float32) / 255.0
        return x[..., None] if x.ndim == 3 else x

    def _check(self):
        if self.encoder is None:
            raise RuntimeError("CNNCompressor must be fit() or load()-ed before use.")

    # ----- training ---------------------------------------------------------------
    def fit(self, train_images: np.ndarray) -> "CNNCompressor":
        tf = _tf()
        c = self.cfg
        tf.keras.utils.set_random_seed(c["seed"])
        x = self._to_tensor(train_images)
        self.encoder, self.decoder, self.autoencoder = build_autoencoder(
            x.shape[1:], c["latent_dim"], bottleneck_channels=c["bottleneck_channels"])
        self.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(c["learning_rate"]),
                                 loss=mse_ssim_loss(c["ssim_weight"]))
        callbacks = []
        if c["validation_split"] > 0:
            callbacks.append(tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True))
        hist = self.autoencoder.fit(x, x, epochs=c["epochs"], batch_size=c["batch_size"],
                                    validation_split=c["validation_split"], shuffle=True,
                                    callbacks=callbacks, verbose=c["verbose"])
        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        return self

    # ----- codec ------------------------------------------------------------------
    def encode(self, image: np.ndarray) -> Payload:
        return self.encode_batch(image[None])[0]

    def decode(self, payload: Payload, shape: tuple[int, int]) -> np.ndarray:
        return self.decode_batch([payload], shape)[0]

    def encode_batch(self, images: np.ndarray) -> list[Payload]:
        self._check()
        z = self.encoder.predict(self._to_tensor(images), verbose=0)
        return [{"latent": v.astype(np.float16)} for v in z]

    def decode_batch(self, payloads: list[Payload], shape: tuple[int, int]) -> np.ndarray:
        self._check()
        z = np.stack([p["latent"].astype(np.float32) for p in payloads])
        rec = self.decoder.predict(z, verbose=0)[..., 0]
        return np.clip(np.rint(rec * 255.0), 0, 255).astype(np.uint8)

    def model_bytes(self) -> int:
        self._check()
        return int(self.decoder.count_params()) * 4  # float32 decoder weights

    # ----- persistence ------------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        self._check()
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.encoder.save(d / "encoder.keras")
        self.decoder.save(d / "decoder.keras")

    def load(self, directory: str | Path) -> "CNNCompressor":
        tf = _tf()
        d = Path(directory)
        self.encoder = tf.keras.models.load_model(d / "encoder.keras", compile=False)
        self.decoder = tf.keras.models.load_model(d / "decoder.keras", compile=False)
        return self
