import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from crop_grading.inference.rice_sample import (
    FEATURES,
    RiceCalibration,
    RicePhotoError,
    analyze_photo,
)


def test_one_photo_counts_multiple_objects_and_identifies_shorter_pieces():
    image = Image.new("RGB", (640, 460), "#254b83")
    draw = ImageDraw.Draw(image)
    for row in range(3):
        for col in range(4):
            x, y = 90 + col * 115, 100 + row * 110
            length = 18 if col == 0 else 43
            draw.ellipse((x, y, x + length, y + 13), fill="#e1d7c3")

    result = analyze_photo(image)

    assert result.features["component_count"] == 12
    assert result.features["short_component_count"] == 3


@pytest.mark.parametrize(
    ("color", "reason"), [("#f1eee1", "blue_background_required"), ("#254b83", "no_visible_grains")]
)
def test_blank_and_wrong_background_photos_route_to_review(color, reason):
    image = Image.new("RGB", (640, 460), color)
    with pytest.raises(RicePhotoError, match=reason):
        analyze_photo(image)


def test_invalid_calibration_cannot_emit_estimates(tmp_path: Path):
    artifact = tmp_path / "rice.json"
    artifact.write_text('{"schema": "farm2fork-rice-pilot-v1", "coefficients": [[0]]}')
    with pytest.raises(ValueError, match="Invalid rice calibration"):
        RiceCalibration.load(artifact)


def test_single_upload_endpoint_returns_visible_measurements_or_referral():
    from scripts.rice_sample_pilot import create_app

    geometry = Image.new("RGB", (640, 460), "#254b83")
    draw = ImageDraw.Draw(geometry)
    for i in range(10):
        x = 35 + 52 * i
        draw.ellipse((x, 150, x + 38, 163), fill="#eee8d8")
    calibration = RiceCalibration(
        "test-v1",
        np.zeros(len(FEATURES)),
        np.ones(len(FEATURES)),
        np.zeros((2, len(FEATURES))),
        np.array([10.0, 2.0]),
        {"component_count": (8, 12), "foreground_share": (0, 1)},
    )
    with TestClient(create_app(calibration)) as client:
        for image, expected in (
            (geometry, ("estimated", 10, 2, 20.0)),
            (Image.new("RGB", (640, 460), "white"), ("review", None, None, None)),
        ):
            data = io.BytesIO()
            image.save(data, format="PNG")
            response = client.post(
                "/pilot/rice/sample", files={"image": ("sample.png", data.getvalue(), "image/png")}
            )
            assert response.status_code == 200
            body = response.json()
            assert (
                tuple(
                    body[key]
                    for key in (
                        "status",
                        "estimatedKernelCount",
                        "estimatedBrokenCount",
                        "estimatedBrokenShareByCountPct",
                    )
                )
                == expected
            )
            assert "grade" not in body
