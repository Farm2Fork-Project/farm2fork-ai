import pytest
from PIL import Image, ImageDraw

from crop_grading.inference.rice_contrast import analyze_contrast
from crop_grading.inference.rice_sample import RicePhotoError


@pytest.mark.parametrize(
    ("background", "framed"),
    [((22, 22, 22), False), ((31, 75, 54), False), ((25, 51, 92), False), ((25, 51, 92), True)],
)
def test_visible_grains_on_contrasting_backgrounds(background, framed):
    frame = Image.new("RGB", (480, 360), background)
    draw = ImageDraw.Draw(frame)
    if framed:
        draw.rectangle((0, 0, 479, 24), fill="black")
        draw.rectangle((0, 335, 479, 359), fill="black")
    for x in range(45, 425, 36):
        for y in range(55, 305, 40):
            draw.ellipse((x, y, x + 16, y + 6), fill=(195, 185, 161))

    result = analyze_contrast(frame)

    assert result.features["component_count"] == 77
    assert result.features["median_length"] > result.features["median_width"]


def test_blank_contrasting_surface_needs_retake():
    with pytest.raises(RicePhotoError, match="no_visible_grains"):
        analyze_contrast(Image.new("RGB", (480, 360), "black"))


def test_thin_background_edges_are_outside_shape_model():
    frame = Image.new("RGB", (480, 360), "black")
    draw = ImageDraw.Draw(frame)
    for y in range(50, 300, 35):
        draw.rectangle((70, y, 410, y + 1), fill="white")

    with pytest.raises(RicePhotoError, match="grain_detail_too_small"):
        analyze_contrast(frame)
