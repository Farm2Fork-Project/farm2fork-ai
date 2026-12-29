"""Research rice estimator for plain surfaces with visible grain contrast."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from crop_grading.inference.buyer_grade import GradeDecision, VisualEvidence, decide, retake
from crop_grading.inference.rice_sample import (
    FEATURES,
    RiceGeometry,
    RicePhotoError,
    geometry_from_mask,
)

SCHEMA = "farm2fork-rice-contrast-v1"
MAX_SIDE = 1280
CAPTURE_HINT = (
    "Spread milled white rice on a plain, contrasting surface and take one overhead photo."
)


def analyze_contrast(photo: Image.Image) -> RiceGeometry:
    frame = ImageOps.exif_transpose(photo).convert("RGB")
    if min(frame.size) < 320:
        raise RicePhotoError("image_resolution_too_low")
    frame.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    rgb = np.asarray(frame, dtype=np.int16)
    edge = max(3, int(min(frame.size) * 0.025))
    strips = (rgb[:edge], rgb[-edge:], rgb[:, :edge], rgb[:, -edge:])
    sides = [part.reshape(-1, 3) for part in strips]
    border = np.concatenate(sides)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    bright = (red >= 39) & (green >= 38)
    blue_tray = (blue - red >= 17) & (blue - green >= 6) & (blue >= 48)
    border_r, border_g, border_b = border.T
    blue_border = (border_b - border_r >= 17) & (border_b - border_g >= 6) & (border_b >= 48)
    # The public tray pictures have a black frame on one or two sides. Pick the
    # most supported plain border colour and mask colours visibly unlike it.
    colors = np.stack([np.median(side, axis=0) for side in sides]).astype(np.int16)
    support = [float((np.abs(border - color).max(axis=1) <= 24).mean()) for color in colors]
    best = int(np.argmax(support))
    color = colors[best]
    # Match the established public-tray condition before picking a border
    # median. Camera frame bars can dominate the very outside of the photo.
    if blue_tray.mean() >= 0.14 and blue_border.mean() >= 0.25:
        background = blue_tray
        visible = ~background & bright
    else:
        if support[best] < 0.50:
            raise RicePhotoError("plain_background_required")
        distance = np.abs(rgb - color).max(axis=2)
        background = distance <= 24
        # White grains are usually brighter than a neutral dark tray. On a
        # coloured surface they may have similar luminance but lower chroma.
        neutral = int(color.max() - color.min()) < 26
        grain_contrast = (rgb.sum(axis=2) >= int(color.sum()) + 42) if neutral else bright
        visible = ~background & grain_contrast
    if float(background.mean()) < 0.12:
        raise RicePhotoError("rice_background_not_visible")
    visible[:edge] = visible[-edge:] = False
    visible[:, :edge] = visible[:, -edge:] = False
    geometry = geometry_from_mask(visible, float(background.mean()))
    # Thinner features have too few pixels across them for this shape model.
    # Chamber reflections and the edges of a tray can dominate such a mask.
    if geometry.features["median_width"] < 3:
        raise RicePhotoError("grain_detail_too_small")
    return geometry


@dataclass(frozen=True)
class ContrastRiceModel:
    version: str
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray
    margin: float
    component_range: tuple[float, float]
    area_range: tuple[float, float]

    @classmethod
    def load(cls, path: Path) -> ContrastRiceModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        version = data["version"]
        if (
            data["schema"] != SCHEMA
            or data["features"] != list(FEATURES)
            or not isinstance(version, str)
            or not version.strip()
        ):
            raise ValueError("Invalid contrasting rice calibration schema")
        arrays = tuple(
            np.asarray(data[name], dtype=float)
            for name in ("center", "scale", "weights", "intercept")
        )
        expected = ((len(FEATURES),), (len(FEATURES),), (2, len(FEATURES)), (2,))
        if (
            any(
                a.shape != s or not np.isfinite(a).all()
                for a, s in zip(arrays, expected, strict=True)
            )
            or (arrays[1] <= 0).any()
        ):
            raise ValueError("Invalid contrasting rice calibration coefficients")
        margin = float(data["margin"])
        components, area = (
            tuple(map(float, data[key])) for key in ("component_range", "area_range")
        )
        if not 0 <= margin <= 1 or any(
            len(bounds) != 2 or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1]
            for bounds in (components, area)
        ):
            raise ValueError("Invalid contrasting rice domain or margin")
        return cls(version, *arrays, margin, components, area)

    def estimate(self, geometry: RiceGeometry) -> tuple[int, float]:
        component = geometry.features["component_count"]
        area = geometry.features["foreground_share"]
        if not (
            self.component_range[0] <= component <= self.component_range[1]
            and self.area_range[0] <= area <= self.area_range[1]
        ):
            raise RicePhotoError("outside_public_calibration_range")
        count, share = (
            self.weights @ ((geometry.vector() - self.center) / self.scale) + self.intercept
        )
        if count < 1:
            raise RicePhotoError("no_estimate")
        return round(float(count)), float(np.clip(share, 0, 1))

    def grade(self, photo: Image.Image) -> GradeDecision:
        try:
            count, share = self.estimate(analyze_contrast(photo))
        except RicePhotoError as exc:
            return retake("rice", str(exc), CAPTURE_HINT)
        return decide(
            VisualEvidence("rice", "visible_broken_share", share, self.margin, self.version, count)
        )
