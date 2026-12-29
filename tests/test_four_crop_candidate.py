import numpy as np
import pytest

from crop_grading.constants import SUPPORTED_GRADE_CROPS
from crop_grading.inference.four_crop_candidate import CropHead, load_heads, save_heads


def _rice_head():
    return CropHead(
        "dino_center",
        ("A", "C", "D"),
        ((np.float32(0),) * 384,) * 3,
        (np.float32(1), np.float32(0), np.float32(-1)),
    )


def test_round_tripped_head_returns_none_of_untrained_grade_b(tmp_path):
    path = tmp_path / "heads.json"
    save_heads(path, {crop: _rice_head() for crop in SUPPORTED_GRADE_CROPS})

    result = load_heads(path)["rice"].probabilities(np.zeros((1, 384)))[0]

    assert result[1] == 0.0
    assert result[0] > result[2] > result[3] > 0.0
    assert sum(result) == pytest.approx(1.0)


def test_invalid_head_dimensions_are_rejected():
    with pytest.raises(ValueError, match="Invalid head dimensions"):
        CropHead("dino_center", ("A", "C", "D"), ((0,),) * 3, (1, 0, -1))


def test_incomplete_release_package_does_not_load(tmp_path):
    path = tmp_path / "heads.json"
    path.write_text('{"schema":"farm2fork-four-crop-candidate-v1","heads":{}}')
    with pytest.raises(ValueError, match="Invalid four-crop model artifact"):
        load_heads(path)
