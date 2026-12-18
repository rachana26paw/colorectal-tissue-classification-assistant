from collections.abc import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def gaussian_blur(image: Image.Image, seed: int = 42) -> Image.Image:
    del seed
    return image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=2.0))


def brightness_1_3(image: Image.Image, seed: int = 42) -> Image.Image:
    del seed
    return ImageEnhance.Brightness(image.convert("RGB")).enhance(1.3)


def brightness_0_7(image: Image.Image, seed: int = 42) -> Image.Image:
    del seed
    return ImageEnhance.Brightness(image.convert("RGB")).enhance(0.7)


def color_shift(image: Image.Image, seed: int = 42) -> Image.Image:
    del seed
    values = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    values[..., 0] *= 0.9
    values[..., 2] *= 1.1
    return Image.fromarray(np.clip(values, 0, 255).astype(np.uint8), mode="RGB")


def gaussian_noise(image: Image.Image, seed: int = 42) -> Image.Image:
    values = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    noise = np.random.default_rng(seed).normal(0.0, 0.05, size=values.shape)
    return Image.fromarray(np.clip((values + noise) * 255.0, 0, 255).astype(np.uint8), mode="RGB")


PERTURBATIONS: dict[str, Callable[[Image.Image, int], Image.Image]] = {
    "gaussian_blur": gaussian_blur,
    "brightness_1_3": brightness_1_3,
    "brightness_0_7": brightness_0_7,
    "color_shift": color_shift,
    "gaussian_noise": gaussian_noise,
}


def apply_perturbation(
    image: Image.Image,
    name: str,
    seed: int = 42,
) -> Image.Image:
    try:
        transform = PERTURBATIONS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown perturbation {name!r}; choose from {tuple(PERTURBATIONS)}") from exc
    return transform(image, seed)
