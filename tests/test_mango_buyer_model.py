"""Boundary tests for the mango research candidate's ordinal acceptance policy."""

import numpy as np
import pytest

from scripts.mango_buyer_model import select_mango_grade


def test_mango_returns_high_scoring_familiar_abc_estimate():
    assert select_mango_grade(np.array([0.1, 0.8, 0.1]), 0.7, 0.65) == ("B", 0.8)


@pytest.mark.parametrize(
    ("probabilities", "similarity"),
    [
        (np.array([0.79, 0.11, 0.10]), 0.9),
        (np.array([0.01, 0.01, 0.98]), 0.60),
        (np.array([0.01, 0.01, 0.01, 0.97]), 0.95),
        (np.array([np.nan, 0.2, 0.8]), 0.95),
    ],
)
def test_mango_abstains_on_inadequate_or_unsupported_evidence(probabilities, similarity):
    grade, score = select_mango_grade(probabilities, similarity, 0.65)
    assert grade is None
    assert 0 <= score <= 1
