"""Shared helpers for the image model test suite (not a test file: no test_ prefix).

Images are float32 arrays (n, size, size, 3) in [0, 255]; the model has predict_proba(images).
"""

import numpy as np
from PIL import Image, ImageFilter


def proba(model, images: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(images), dtype=float)


def predict(model, images: np.ndarray) -> np.ndarray:
    return proba(model, images).argmax(axis=1)


def _per_image(images: np.ndarray, change) -> np.ndarray:
    out = [np.asarray(change(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))), dtype=np.float32)
           for img in images]
    return np.stack(out)


def flip(images: np.ndarray, strength=True) -> np.ndarray:
    return images[:, :, ::-1, :].copy()


def brightness(images: np.ndarray, strength: float) -> np.ndarray:
    """Darker by `strength` (0.2 = 20% darker): an overcast day or a shadow."""
    return np.clip(images * (1 - strength), 0, 255).astype(np.float32)


def noise(images: np.ndarray, strength: float) -> np.ndarray:
    """Gaussian sensor noise with standard deviation `strength` (pixel units)."""
    rng = np.random.default_rng(0)
    return np.clip(images + rng.normal(0, strength, images.shape), 0, 255).astype(np.float32)


def blur(images: np.ndarray, strength: float) -> np.ndarray:
    """Slightly out of focus: Gaussian blur of radius `strength` pixels."""
    return _per_image(images, lambda img: img.filter(ImageFilter.GaussianBlur(strength)))


def rotate(images: np.ndarray, strength: float) -> np.ndarray:
    """Phone held at an angle: rotation by `strength` degrees, borders filled from the edge."""
    return _per_image(images, lambda img: img.rotate(strength, resample=Image.Resampling.BILINEAR,
                                                     fillcolor=tuple(int(c) for c in np.asarray(img)[0, 0])))


PERTURBATIONS = {"brightness": (brightness, "brightness"), "noise": (noise, "noise_std"),
                 "blur": (blur, "blur_radius"), "rotate": (rotate, "rotate_degrees")}
