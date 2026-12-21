"""CPU research prototype for visible white-rice measurements from a spread sample."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

SCHEMA = "farm2fork-rice-pilot-v1"
TARGETS = ("count", "broken_count")
FEATURES = (
    "component_count",
    "short_component_count",
    "foreground_area",
    "foreground_share",
    "median_length",
    "median_width",
    "median_area",
    "length_p85",
    "area_p85",
    "merged_area_share",
    "eroded_count_1",
    "eroded_count_2",
    "eroded_count_3",
    "eroded_count_4",
    "eroded_count_5",
    "small_components",
    "medium_components",
    "long_components",
    "wide_components",
    "blue_share",
)
MAX_SIDE = 2048
MIN_SIDE = 320
CROSS = ndimage.generate_binary_structure(2, 1)


class RicePhotoError(ValueError):
    """An image without the visibility or background required for this pilot."""


@dataclass(frozen=True)
class RiceGeometry:
    features: dict[str, float]

    def vector(self) -> np.ndarray:
        return np.asarray([self.features[name] for name in FEATURES], dtype=np.float64)


def _shapes(mask: np.ndarray):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    y, x = np.nonzero(mask)
    indices = labels[y, x]
    counts = np.bincount(indices, minlength=count + 1)
    valid = np.flatnonzero(counts >= 5)
    if not valid.size:
        raise RicePhotoError("no_visible_grains")
    area = counts[valid]

    def means(weights):
        return np.bincount(indices, weights=weights, minlength=count + 1)[valid] / area

    mx, my = means(x), means(y)
    xx, yy, xy = means(x * x) - mx * mx, means(y * y) - my * my, means(x * y) - mx * my
    root = np.sqrt(np.maximum((xx - yy) ** 2 + 4 * xy**2, 0))
    length = 4 * np.sqrt(np.maximum((xx + yy + root) / 2, 0))
    width = 4 * np.sqrt(np.maximum((xx + yy - root) / 2, 0))
    return area, length, width


def analyze_photo(source: Image.Image) -> RiceGeometry:
    image = ImageOps.exif_transpose(source).convert("RGB")
    if min(image.size) < MIN_SIDE:
        raise RicePhotoError("image_resolution_too_low")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    rgb = np.asarray(image, dtype=np.int16)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    blue_background = (blue - red >= 17) & (blue - green >= 6) & (blue >= 48)
    blue_share = float(blue_background.mean())
    height, width = red.shape
    edge_size = max(3, int(min(height, width) * 0.02))
    edge = np.concatenate(
        (
            blue_background[:edge_size].ravel(),
            blue_background[-edge_size:].ravel(),
            blue_background[:, :edge_size].ravel(),
            blue_background[:, -edge_size:].ravel(),
        )
    )
    if blue_share < 0.14 or edge.mean() < 0.25:
        raise RicePhotoError("blue_background_required")

    # A light grain reflects more red than the surrounding blue tray.
    mask = (~blue_background) & (red >= 39) & (green >= 38)
    mask[:edge_size] = mask[-edge_size:] = False
    mask[:, :edge_size] = mask[:, -edge_size:] = False
    return geometry_from_mask(mask, blue_share)


def geometry_from_mask(mask: np.ndarray, background_share: float) -> RiceGeometry:
    area, length, width = _shapes(mask)
    if len(area) < 4:
        raise RicePhotoError("no_visible_grains")

    longest = float(np.quantile(length, 0.85))
    median_area = float(np.median(area))
    median_width = float(np.median(width))
    # Long objects can be joined kernels. This raw count is an explicit comparator.
    short = length < 0.68 * longest
    eroded_counts = []
    eroded = mask
    for _ in range(5):
        eroded = ndimage.binary_erosion(eroded, structure=CROSS)
        labels, count = ndimage.label(eroded)
        counts = np.bincount(labels.ravel(), minlength=count + 1)
        eroded_counts.append(int(np.count_nonzero(counts[1:] >= 3)))

    feature_values = (
        len(area),
        np.count_nonzero(short),
        area.sum(),
        area.sum() / mask.size,
        np.median(length),
        median_width,
        median_area,
        longest,
        np.quantile(area, 0.85),
        area[area > 2.5 * median_area].sum() / area.sum(),
        *eroded_counts,
        np.count_nonzero(area < 0.55 * median_area),
        np.count_nonzero(~short),
        np.count_nonzero(length > 1.3 * longest),
        np.count_nonzero(width > 1.75 * median_width),
        background_share,
    )
    return RiceGeometry(dict(zip(FEATURES, map(float, feature_values), strict=True)))


@dataclass(frozen=True)
class RiceCalibration:
    version: str
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercepts: np.ndarray
    tested_ranges: dict[str, tuple[float, float]]

    @classmethod
    def load(cls, path: Path) -> RiceCalibration:
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if artifact["schema"] != SCHEMA or artifact["features"] != list(FEATURES):
                raise ValueError("schema or feature list mismatch")
            if artifact["targets"] != list(TARGETS):
                raise ValueError("target mismatch")
            center, scale, coefficients, intercepts = (
                np.array(artifact[key], dtype=np.float64)
                for key in ("center", "scale", "coefficients", "intercepts")
            )
            shapes = ((len(FEATURES),), (len(FEATURES),), (len(TARGETS), len(FEATURES)), (2,))
            for value, shape in zip((center, scale, coefficients, intercepts), shapes, strict=True):
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("invalid shape or numerical value")
            if (scale <= 0).any():
                raise ValueError("scale must be positive")
            ranges = {}
            for name, bounds in artifact["tested_ranges"].items():
                low, high = map(float, bounds)
                if name not in FEATURES or not np.isfinite([low, high]).all() or not low < high:
                    raise ValueError("invalid applicability range")
                ranges[name] = low, high
            if set(ranges) != {"foreground_share", "component_count"}:
                raise ValueError("required applicability ranges are missing")
            if not isinstance(artifact["version"], str) or not artifact["version"].strip():
                raise ValueError("model version missing")
            return cls(artifact["version"], center, scale, coefficients, intercepts, ranges)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Invalid rice calibration file: {path}") from exc

    def applicable(self, geometry: RiceGeometry) -> bool:
        return all(
            bounds[0] <= geometry.features[name] <= bounds[1]
            for name, bounds in self.tested_ranges.items()
        )

    def estimate(self, geometry: RiceGeometry) -> tuple[int, int]:
        features = (geometry.vector() - self.center) / self.scale
        outputs = np.maximum(0.0, self.coefficients @ features + self.intercepts)
        count, broken = (round(value) for value in outputs)
        return count, min(count, broken)


def estimate_buyer_photo(image: Image.Image, calibration: RiceCalibration) -> tuple[int, int]:
    if max(image.size) < 1600:
        raise RicePhotoError("use_full_resolution")
    frame = ImageOps.exif_transpose(image).convert("RGB")
    frame.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    encoded = io.BytesIO()
    frame.save(encoded, "JPEG", quality=85)
    with Image.open(encoded) as normalized:
        sample = analyze_photo(normalized)
    if not calibration.applicable(sample):
        raise RicePhotoError("outside_public_calibration_range")
    count, broken = calibration.estimate(sample)
    if not count:
        raise RicePhotoError("no_estimate")
    return count, broken
