"""Tests for the opt-in maize mismatch rule and its failure handling."""

import math
from dataclasses import replace

import pytest
import torch
from PIL import Image

from crop_grading.inference.maize_identity import MaizeIdentityGuard
from crop_grading.service.crop_match import CropMatchChecker


def guard(raw, baseline):
    checker = CropMatchChecker(
        encode_image=lambda _image: torch.tensor(raw, dtype=torch.float64),
        class_names=("maize", "wheat"),
        class_embeddings=torch.tensor([[baseline, 0.0], [-baseline, 0.0]], dtype=torch.float64),
        min_probability=0.5,
    )
    return MaizeIdentityGuard(
        checker,
        coefficients=torch.tensor([-1.0, 0.0], dtype=torch.float64),
        intercept=-0.85,
        clip_cutoff=0.2,
        linear_cutoff=0.48,
        version="test",
    )


@pytest.mark.parametrize(
    ("vector", "baseline", "expected"),
    [
        ((1.0, 0.0), -0.03, False),
        ((-1.0, 0.0), 0.03, True),
        ((1.0, 0.0), 0.03, True),
        ((0.0, 0.0), 0.03, False),
        ((math.nan, 0.0), 0.03, False),
    ],
)
def test_wrong_crop_referral_requires_both_maize_scores_to_be_low(vector, baseline, expected):
    result, score = guard(vector, baseline).assess(Image.new("RGB", (10, 10)))
    assert result == expected
    assert 0 <= score <= 1


def test_strict_rule_skips_dino_when_clip_supports_maize():
    def unexpected_dino(_image):
        pytest.fail("DINO should only run after a low CLIP maize score")

    model = replace(guard((1.0, 0.0), 0.03), clip_cutoff=0.5, dino_embed=unexpected_dino)
    passed, score = model.assess(Image.new("RGB", (10, 10)))
    assert passed is True
    assert score >= 0.5


@pytest.mark.parametrize(("value", "expected"), [(-1.0, True), (1.0, False)])
def test_strict_rule_uses_dino_features_when_clip_is_below_cutoff(value, expected):
    model = replace(
        guard((1.0, 0.0), -0.03),
        clip_cutoff=0.5,
        dino_embed=lambda _image: torch.tensor((value, 0.0)),
    )
    passed, _score = model.assess(Image.new("RGB", (10, 10)))
    assert passed is expected
