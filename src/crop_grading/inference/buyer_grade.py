"""Versioned visual grades for the pictured sample in the Farm2Fork research workflow."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

from crop_grading.constants import GRADE_CLASSES, SUPPORTED_GRADE_CROPS

RUBRIC_VERSION = "farm2fork-visual-v0"
# Proposed count-fraction bands for the research workflow. These are kept
# separate from training labels and from physical inspection standards.
CUT_POINTS = {"wheat": (0.05, 0.15, 0.30), "rice": (0.05, 0.15, 0.30), "maize": (0.05, 0.15, 0.30)}
GRAIN_METRIC = {
    "wheat": "visible_defect_share",
    "rice": "visible_broken_share",
    "maize": "visible_defect_share",
}
MANGO_APPEARANCE = {
    "A": "The visible appearance matches the model's highest surface-condition class.",
    "B": "The visible appearance matches the model's intermediate surface-condition class.",
    "C": "The visible appearance matches the model's lower surface-condition class.",
    "D": "The visible appearance matches the model's severe external deterioration class.",
}


@dataclass(frozen=True)
class VisualEvidence:
    crop: str
    metric: str
    value: float | str
    uncertainty: float | None
    model_version: str
    assessed_count: int


@dataclass(frozen=True)
class GradeDecision:
    crop: str
    status: str
    grade: str | None
    reason: str
    reason_code: str
    evidence: VisualEvidence | None
    rubric_version: str = RUBRIC_VERSION


def retake(
    crop: str, reason_code: str, reason: str, evidence: VisualEvidence | None = None
) -> GradeDecision:
    return GradeDecision(crop, "retake", None, reason, reason_code, evidence)


def decide(evidence: VisualEvidence) -> GradeDecision:
    crop = evidence.crop
    if crop not in SUPPORTED_GRADE_CROPS or evidence.assessed_count < 1:
        raise ValueError("Invalid crop or assessed count")
    if crop == "mango":
        if evidence.metric != "visible_surface_class" or evidence.value not in GRADE_CLASSES:
            raise ValueError("Invalid mango grade evidence")
        return GradeDecision(
            crop,
            "graded",
            evidence.value,
            MANGO_APPEARANCE[evidence.value],
            "surface_class",
            evidence,
        )

    if evidence.metric != GRAIN_METRIC[crop] or isinstance(evidence.value, str):
        raise ValueError("Invalid grain grade evidence")
    share, uncertainty = evidence.value, evidence.uncertainty
    if not math.isfinite(share) or not 0 <= share <= 1:
        raise ValueError("Invalid visible defect share")
    if uncertainty is None or not math.isfinite(uncertainty) or not 0 <= uncertainty <= 1:
        raise ValueError("Invalid measurement uncertainty")
    thresholds = CUT_POINTS[crop]
    lower = bisect_right(thresholds, max(0.0, share - uncertainty))
    upper = bisect_right(thresholds, min(1.0, share + uncertainty))
    if lower != upper:
        return retake(
            crop,
            "grade_uncertain",
            "The estimate spans more than one visual grade. Try another clear sample photo.",
            evidence,
        )
    trait = "broken" if crop == "rice" else "visibly defective"
    return GradeDecision(
        crop,
        "graded",
        GRADE_CLASSES[lower],
        f"Estimated {share:.0%} {trait} among {evidence.assessed_count} assessable grains.",
        "visible_count_share",
        evidence,
    )
