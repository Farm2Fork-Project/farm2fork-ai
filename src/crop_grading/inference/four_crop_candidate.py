"""Portable per-crop grading heads for the four-crop release candidate."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from crop_grading.constants import GRADE_CLASSES, SUPPORTED_GRADE_CROPS

SCHEMA = "farm2fork-four-crop-candidate-v1"
FEATURE_FAMILIES = {
    "b0_center": 1280,
    "b0_views": 2560,
    "dino_center": 384,
    "dino_views": 768,
    "combined_views": 3328,
}


@dataclass(frozen=True)
class CropHead:
    feature_family: str
    grades: tuple[str, ...]
    coefficients: tuple[tuple[float, ...], ...]
    intercepts: tuple[float, ...]

    def __post_init__(self):
        size = FEATURE_FAMILIES.get(self.feature_family)
        if self.grades != tuple(grade for grade in GRADE_CLASSES if grade in self.grades):
            raise ValueError("Invalid grade ordering")
        if size is None or len(self.grades) < 3:
            raise ValueError("Invalid feature family or grade set")
        weights = np.asarray(self.coefficients, dtype=np.float64)
        intercepts = np.asarray(self.intercepts, dtype=np.float64)
        if weights.shape != (len(self.grades), size) or intercepts.shape != (len(self.grades),):
            raise ValueError("Invalid head dimensions")
        if not np.isfinite(weights).all() or not np.isfinite(intercepts).all():
            raise ValueError("Invalid head weights")

    def probabilities(self, matrix: np.ndarray) -> np.ndarray:
        logits = matrix @ np.asarray(self.coefficients).T + np.asarray(self.intercepts)
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        result = np.zeros((len(matrix), len(GRADE_CLASSES)))
        result[:, [GRADE_CLASSES.index(grade) for grade in self.grades]] = weights / weights.sum(
            axis=1, keepdims=True
        )
        return result


def save_heads(path: Path, heads: dict[str, CropHead]) -> None:
    if set(heads) != set(SUPPORTED_GRADE_CROPS):
        raise ValueError("The candidate requires exactly four trained crop heads")
    payload = {
        "schema": SCHEMA,
        "heads": {
            crop: {
                "feature_family": head.feature_family,
                "grades": head.grades,
                "coefficients": np.asarray(head.coefficients, dtype=float).tolist(),
                "intercepts": np.asarray(head.intercepts, dtype=float).tolist(),
            }
            for crop, head in heads.items()
        },
    }
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


def load_heads(path: Path) -> dict[str, CropHead]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["schema"] != SCHEMA or set(payload["heads"]) != set(SUPPORTED_GRADE_CROPS):
            raise ValueError("Incorrect model schema or crop set")
        return {
            crop: CropHead(
                value["feature_family"],
                tuple(value["grades"]),
                tuple(tuple(row) for row in value["coefficients"]),
                tuple(value["intercepts"]),
            )
            for crop, value in payload["heads"].items()
        }
    except (TypeError, KeyError, AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid four-crop model artifact: {path}") from exc
