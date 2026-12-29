import torch
from PIL import Image

from crop_grading.inference.maize_detector import (
    GRID,
    CenterDetector,
    Detection,
    MaizeDetector,
    decode,
)
from crop_grading.inference.maize_patch_head import DefectNet, PatchDefectHead


def test_decode_retains_one_box_per_peak():
    heat = torch.full((1, 1, GRID, GRID), -20.0)
    geometry = torch.zeros(1, 4, GRID, GRID)
    quality = torch.zeros(1, 3, GRID, GRID)
    heat[0, 0, 10, 15:17] = torch.tensor([10.0, 8.0])
    quality[0, 1, 10, 15] = 5

    detections = decode((heat, geometry, quality), 0.3)

    assert len(detections) == 1
    assert detections[0].box == (15 / GRID, 10 / GRID, 16 / GRID, 11 / GRID)
    assert detections[0].category == 1
    assert detections[0].defect_probability > 0.99


def test_impurities_do_not_count_toward_minimum_sample_size():
    model = MaizeDetector(CenterDetector(), 0.3, 0.06, "test")
    kernel = Detection((0, 0, 1, 1), 0.9, 1, 0.95)
    impurity = Detection((0, 0, 1, 1), 0.9, 2, 0.95)

    assert model.grade([kernel] * 6 + [impurity] * 4).reason_code == "too_few_kernels"
    result = model.grade([kernel] * 10 + [impurity])
    assert result.grade == "D"
    assert result.evidence.assessed_count == 10


def test_calibrated_share_is_used_for_the_grade():
    model = MaizeDetector(CenterDetector(), 0.3, 0.02, "test", share_scale=2, share_offset=-0.4)
    kernel = Detection((0, 0, 1, 1), 0.9, 0, 0.25)

    result = model.grade([kernel] * 10)

    assert result.grade == "B"
    assert abs(result.evidence.value - 0.1) < 1e-8
    assert model.defect_share([Detection((0, 0, 1, 1), 1, 0, 0)]) == 0


def test_patch_head_keeps_score_order_across_batches():
    network = DefectNet()
    with torch.no_grad():
        network.output.weight.zero_()
        network.output.bias.fill_(0.5)
    model = PatchDefectHead.load({"weights": network.state_dict(), "slope": 2.0, "intercept": -1.0})

    scores = model.scores([Image.new("L", (9, 15))] * 49)

    assert scores.tolist() == [0.5] * 49
