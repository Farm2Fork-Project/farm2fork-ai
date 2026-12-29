"""CPU segmentation and learned defect scoring for one spread grain sample."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.special import expit

SCHEMA = "farm2fork-visible-kernels-v0"
MAX_SIDE = 1152
MIN_INPUT_SIDE = 300
MAX_MERGED_AREA_FRACTION = 0.28
CONNECTED = np.ones((3, 3), dtype=bool)
FEATURE_COUNT = 27


class KernelPhotoError(ValueError):
    """The visible grain sample cannot be measured from this frame."""


@dataclass(frozen=True)
class Patch:
    rgb: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class KernelRegions:
    patches: tuple[Patch, ...]
    merged_area_fraction: float


def _crop_patch(rgb: np.ndarray, mask: np.ndarray) -> Patch:
    y, x = np.nonzero(mask)
    boundary = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
    return Patch(rgb[boundary].copy(), mask[boundary].copy())


def isolated_view(source: Image.Image, side: int) -> Patch | None:
    """One side of a paired GrainSet picture of a single physical kernel."""
    rgb = np.asarray(source.convert("RGB"))
    half = rgb.shape[1] // 2
    view = rgb[:, :half] if side == 0 else rgb[:, half:]
    mask = np.max(view, axis=2) >= 32
    labels, count = ndimage.label(mask, structure=CONNECTED)
    areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    if areas.size == 0 or areas.max() < 30:
        return None
    return _crop_patch(view, ndimage.binary_fill_holes(labels == (areas.argmax() + 1)))


def regions(frame: Image.Image) -> KernelRegions:
    image = ImageOps.exif_transpose(frame).convert("RGB")
    if min(image.size) < MIN_INPUT_SIDE:
        raise KernelPhotoError("image_too_small")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    rgb = np.asarray(image)
    edge = max(4, int(min(image.size) * 0.025))
    border = np.concatenate(
        (
            rgb[:edge].reshape(-1, 3),
            rgb[-edge:].reshape(-1, 3),
            rgb[:, :edge].reshape(-1, 3),
            rgb[:, -edge:].reshape(-1, 3),
        )
    )
    color = np.median(border, axis=0).astype(np.int16)
    border_distance = np.abs(border.astype(np.int16) - color).max(axis=1)
    if np.mean(border_distance <= 24) < 0.65:
        raise KernelPhotoError("plain_background_required")
    threshold = max(24, np.quantile(border_distance, 0.65) + 12)
    mask = np.abs(rgb.astype(np.int16) - color).max(axis=2) > threshold
    mask[:edge] = mask[-edge:] = False
    mask[:, :edge] = mask[:, -edge:] = False
    mask = ndimage.binary_opening(mask, structure=CONNECTED)
    labels, n = ndimage.label(mask, structure=CONNECTED)
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    min_area = max(18, int(mask.size * 0.000035))
    labels_with_area = np.flatnonzero(areas[1:] >= min_area) + 1
    if len(labels_with_area) < 10:
        raise KernelPhotoError("too_few_kernels")
    labeled_areas = areas[labels_with_area]
    max_area = min(4.0 * np.median(labeled_areas), mask.size * 0.045)
    merged = labeled_areas > max_area
    slices = ndimage.find_objects(labels)
    patches = []
    for label in labels_with_area[~merged]:
        region = slices[label - 1]
        if region is not None:
            local = ndimage.binary_fill_holes(labels[region] == label)
            patches.append(Patch(rgb[region].copy(), local))
    if len(patches) < 10:
        raise KernelPhotoError("too_few_kernels")
    return KernelRegions(tuple(patches), float(labeled_areas[merged].sum() / labeled_areas.sum()))


def features(patch: Patch) -> np.ndarray:
    pixels = patch.rgb[patch.mask].astype(np.float32) / 255.0
    # Color ratios, shape, and distributions over the kernel itself. Background
    # pixels and native pixel area are not fed to the defect classifier.
    brightness = pixels.mean(axis=1)
    colors = pixels / np.maximum(0.02, pixels.sum(axis=1, keepdims=True))
    measures = [
        min(patch.mask.shape) / max(patch.mask.shape),
        patch.mask.mean(),
        brightness.std(),
    ]
    for values in (pixels, colors):
        measures.extend(np.quantile(values, (0.10, 0.50, 0.90), axis=0).ravel())
    measures.extend(np.quantile(brightness, (0.05, 0.25, 0.75, 0.95)))
    measures.extend((np.mean(brightness < 0.25), np.mean(brightness > 0.75)))
    return np.asarray(measures, dtype=np.float64)


@dataclass(frozen=True)
class KernelModel:
    crop: str
    version: str
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    share_scale: float
    share_offset: float
    error_margin: float

    def __post_init__(self):
        arrays = (self.center, self.scale, self.coefficients)
        if self.crop not in {"wheat", "maize"} or not self.version:
            raise ValueError("Invalid kernel model identity")
        if any(a.shape != (FEATURE_COUNT,) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Invalid kernel model features")
        numbers = (self.intercept, self.share_scale, self.share_offset, self.error_margin)
        if (self.scale <= 0).any() or not np.isfinite(numbers).all():
            raise ValueError("Invalid kernel model scale or coefficients")
        if self.share_scale < 0 or not 0 <= self.error_margin <= 1:
            raise ValueError("Invalid count-share calibration")

    def probabilities(self, patches: tuple[Patch, ...]) -> np.ndarray:
        samples = np.stack([features(patch) for patch in patches])
        return expit((samples - self.center) / self.scale @ self.coefficients + self.intercept)

    def share(self, sample: KernelRegions) -> float:
        raw = float(self.probabilities(sample.patches).mean())
        return float(np.clip(self.share_scale * raw + self.share_offset, 0, 1))

    @classmethod
    def load(cls, path: Path) -> KernelModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop("schema", None) != SCHEMA:
            raise ValueError("Invalid kernel model schema")
        for key in ("center", "scale", "coefficients"):
            data[key] = np.asarray(data[key], dtype=float)
        return cls(**data)
