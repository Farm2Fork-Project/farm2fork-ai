"""Isolate one mango on a plain surface so grading sees skin, not background."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

WORK_SIDE = 320
CROP_SIDE = 256
NEUTRAL = 128


@dataclass(frozen=True)
class Fruit:
    image: Image.Image  # colour-balanced square crop, background replaced by grey
    area: float  # mask share of the frame
    fill: float  # mask share of its fitted ellipse overlap (1 = a clean ellipse)
    background_noise: float  # residual spread of the border after a smooth fit
    surface: tuple[float, float]  # surface brightness and colourfulness, 0-255

    @property
    def usable(self) -> bool:
        """One whole fruit on a plain surface. Piles, boxes and clutter fail."""
        brightness, colourfulness = self.surface
        return (
            0.04 <= self.area <= 0.93
            and self.fill >= 0.86
            and self.background_noise <= 14
            and brightness >= 90
            and colourfulness <= 70
        )


def _design(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1)


def _background(pixels: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a smooth surface to the border, dropping fruit that touches the edge."""
    height, width, _ = pixels.shape
    y, x = np.mgrid[-1 : 1 : height * 1j, -1 : 1 : width * 1j]
    band = max(3, round(min(height, width) * 0.04))
    border = np.ones((height, width), bool)
    border[band:-band, band:-band] = False
    design, values = _design(y[border], x[border]), pixels[border]
    # Plain surfaces are the least colourful part of the border.
    chroma = values.max(1) - values.min(1)
    keep = chroma <= np.quantile(chroma, 0.6)
    coefficients = None
    for _ in range(4):
        coefficients = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        error = np.abs(values - design @ coefficients).mean(1)
        keep = error <= max(6.0, 2.5 * np.median(error[keep]))
    noise = float(np.sqrt(np.mean((values[keep] - design[keep] @ coefficients) ** 2)))
    if keep.mean() < 0.2:
        noise = float("inf")
    return _design(y, x) @ coefficients, noise


def _otsu(values: np.ndarray) -> float:
    counts, edges = np.histogram(values, bins=128)
    centers = (edges[:-1] + edges[1:]) / 2
    low = np.cumsum(counts)
    high = low[-1] - low
    total = np.cumsum(counts * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = low * high * (total / low - (total[-1] - total) / high) ** 2
    return float(centers[np.nanargmax(between[:-1])])


def isolate(image: Image.Image) -> Fruit | None:
    frame = ImageOps.exif_transpose(image).convert("RGB")
    small = frame.copy()
    small.thumbnail((WORK_SIDE, WORK_SIDE), Image.Resampling.BOX)
    pixels = np.asarray(small, dtype=np.float64)
    if min(pixels.shape[:2]) < 32:
        return None
    background, noise = _background(pixels)
    difference = pixels - background
    light = difference.mean(2)
    colour = np.linalg.norm(difference - light[..., None], axis=2)
    # Shadows change brightness, skin changes colour; dark rot changes both.
    distance = ndimage.gaussian_filter(colour + 0.35 * np.abs(light), 1.5)
    mask = distance > np.clip(_otsu(distance), 8, 45)
    radius = max(2, round(min(mask.shape) * 0.02))
    disk = np.hypot(*np.mgrid[-radius : radius + 1, -radius : radius + 1]) <= radius
    # Opening removes the stalk; filling restores dark blemishes inside the fruit.
    mask = ndimage.binary_opening(ndimage.binary_fill_holes(mask), disk)
    labels, count = ndimage.label(mask)
    if count == 0:
        return None
    sizes = ndimage.sum_labels(mask, labels, range(1, count + 1))
    mask = labels == int(np.argmax(sizes)) + 1
    mask = ndimage.binary_fill_holes(mask)

    rows, columns = np.nonzero(mask)
    center = np.array([rows.mean(), columns.mean()])
    offsets = np.stack([rows, columns]) - center[:, None]
    covariance = np.cov(offsets) + np.eye(2) * 1e-6
    grid = np.stack(np.mgrid[: mask.shape[0], : mask.shape[1]]).reshape(2, -1) - center[:, None]
    ellipse = (np.einsum("ij,ij->j", grid, np.linalg.solve(covariance, grid)) <= 4).reshape(
        mask.shape
    )
    fill = float((mask & ellipse).sum() / (mask | ellipse).sum())

    # Use the surface as the white reference, keeping the correction moderate.
    reference = np.median(background[~mask], axis=0) if (~mask).any() else np.full(3, 200.0)
    gain = np.clip(reference.mean() / np.maximum(reference, 1), 0.7, 1.4)
    exposure = np.clip(200 / max(reference.mean(), 1), 0.75, 1.5)

    scale = np.array(frame.size)[::-1] / np.array(mask.shape)
    top, left = (np.array([rows.min(), columns.min()]) * scale).astype(int)
    bottom, right = np.ceil((np.array([rows.max(), columns.max()]) + 1) * scale).astype(int)
    crop = np.asarray(frame.crop((left, top, right, bottom)), dtype=np.float64)
    full = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        frame.size, Image.Resampling.BILINEAR
    )
    alpha = np.asarray(full.crop((left, top, right, bottom)), dtype=np.float64)[..., None] / 255
    balanced = np.clip(crop * gain * exposure, 0, 255)
    result = (balanced * alpha + NEUTRAL * (1 - alpha)).astype(np.uint8)
    square = ImageOps.pad(
        Image.fromarray(result),
        (CROP_SIDE, CROP_SIDE),
        method=Image.Resampling.BICUBIC,
        color=(NEUTRAL,) * 3,
    )
    surface = (float(reference.mean()), float(reference.max() - reference.min()))
    return Fruit(square, float(mask.mean()), fill, noise, surface)
