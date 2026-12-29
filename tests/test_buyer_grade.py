import pytest

from crop_grading.inference.buyer_grade import VisualEvidence, decide


def test_wheat_grade_uses_visible_defect_share_and_explains_it():
    evidence = VisualEvidence("wheat", "visible_defect_share", 0.10, 0.02, "test-model", 40)
    result = decide(evidence)

    assert result.grade == "B"
    assert result.status == "graded"
    assert result.evidence == evidence
    assert result.rubric_version == "farm2fork-visual-v0"
    assert "40" in result.reason


def test_review_when_interval_crosses_a_grade_boundary():
    result = decide(VisualEvidence("rice", "visible_broken_share", 0.15, 0.02, "test", 100))
    assert result.grade is None
    assert result.status == "retake"
    assert result.reason_code == "grade_uncertain"


def test_mango_explanation_never_invents_a_named_blemish():
    result = decide(VisualEvidence("mango", "visible_surface_class", "C", None, "test", 1))
    assert result.grade == "C"
    assert "visible appearance" in result.reason


@pytest.mark.parametrize("share", [-0.1, 1.1, float("nan")])
def test_invalid_estimates_never_become_a_grade(share):
    with pytest.raises(ValueError):
        decide(VisualEvidence("maize", "visible_defect_share", share, 0.01, "test", 30))
