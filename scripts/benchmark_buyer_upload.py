"""Replay public examples and supplied-photo diagnostics through the grading API."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path

from buyer_grade_pilot import CROPS, DEFAULT_KERNELS, RESULTS, ROOT, PilotModels, create_app
from fastapi.testclient import TestClient
from PIL import Image

MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
WHEAT = ROOT / "data/raw/wheat-buyer-holdout/images/Grainset_wheat_2021-12-03-16-59-12_U_p600s.jpg"
RICE = ROOT / "data/raw/africarice-white/images/ID_0F9661.png"
MANGO = ROOT / "data/raw/mango/Grading_dataset/Extra_Class/IMG_20210703_143408.jpg"
MAIZE = DEFAULT_KERNELS / "maize_demo.jpg"


def upload(client, crop, data, mime="image/png"):
    start = time.perf_counter()
    response = client.post(
        "/pilot/buyer-grade", data={"crop": crop}, files={"image": ("photo", data, mime)}
    )
    return {
        "http_status": response.status_code,
        "latency_ms": round(1_000 * (time.perf_counter() - start), 1),
        "result": response.json(),
    }


def image_upload(client, crop, path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        mime = MIME[image.format]
    return {
        "path": str(path.relative_to(ROOT.parent)),
        "sha256": hashlib.sha256(data).hexdigest(),
        **upload(client, crop, data, mime),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples = [
        ("wheat", WHEAT, None),
        ("rice", RICE, "D"),
        ("mango", MANGO, "A"),
        ("maize", MAIZE, "D"),
    ]
    with TestClient(create_app(PilotModels.load())) as client:
        demos = [image_upload(client, crop, path) for crop, path, _ in examples]
        for prediction, (crop, _, expected) in zip(demos, examples, strict=True):
            assert prediction["http_status"] == 200
            result = prediction["result"]
            assert result["crop"] == crop and result["grade"] == expected, prediction
            assert result["release_status"] == "research_pilot" and result["reason"]

        rejected = {
            "corrupt_image": upload(client, "rice", b"not an image"),
            "unsupported_mime": upload(client, "rice", b"not an image", "application/pdf"),
            "unsupported_crop": upload(client, "barley", b"not an image"),
        }
        assert [row["http_status"] for row in rejected.values()] == [400, 415, 422]
        buffer = io.BytesIO()
        Image.new("RGB", (1600, 1200), "#334874").save(buffer, "PNG")
        blanks = {crop: upload(client, crop, buffer.getvalue()) for crop in CROPS}
        assert all(row["result"]["status"] == "retake" for row in blanks.values())
        mismatches = [
            image_upload(client, crop, path)
            for crop, _, _ in examples
            for actual_crop, path, _ in examples
            if crop != actual_crop
        ]

        cases = []
        manifest = RESULTS / "field-diagnostic-2026-10-14-01/manifest.csv"
        with manifest.open(newline="", encoding="utf-8") as handle:
            for reference in csv.DictReader(handle):
                path = ROOT / "data/field_test" / reference["image_path"]
                row = image_upload(client, reference["crop_label"], path)
                if row["sha256"] != reference["sha256"]:
                    raise ValueError(f"Supplied photo changed: {path}")
                cases.append({"source_grade": reference["grade_label"], **row})

    report = {
        "scope": "Loopback-free multipart ASGI requests using the real local model artifacts.",
        "examples": demos,
        "invalid_uploads": rejected,
        "blank_photo": blanks,
        "cross_crop_diagnostic": mismatches,
        "supplied_diagnostic": cases,
        "supplied_status_counts": dict(
            Counter(row["result"].get("status", "error") for row in cases)
        ),
    }
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "examples": [x["result"] for x in demos],
                "supplied": report["supplied_status_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
