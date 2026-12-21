import pytest
from PIL import Image, ImageDraw

from crop_grading.inference.visible_kernels import KernelPhotoError, regions


def test_spread_grain_photo_segments_separate_objects():
    photo = Image.new("RGB", (640, 480), "#294b78")
    draw = ImageDraw.Draw(photo)
    for line in range(3):
        for col in range(5):
            x, y = 90 + 92 * col, 110 + 100 * line
            draw.ellipse((x, y, x + 24, y + 15), fill="#d6a349")

    result = regions(photo)

    assert len(result.patches) == 15
    assert result.merged_area_fraction == pytest.approx(0)


def test_blank_plate_requests_new_photo():
    with pytest.raises(KernelPhotoError, match="too_few_kernels"):
        regions(Image.new("RGB", (640, 480), "#294b78"))
