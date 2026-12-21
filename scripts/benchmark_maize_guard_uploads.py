"""Replay photographed maize and wrong-crop controls through real local uploads."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from buyer_grade_pilot import PilotModels, create_app
from fastapi.testclient import TestClient
from PIL import Image
from train_maize_detector import read_csv

from crop_grading.inference.maize_identity import MaizeIdentityGuard

MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


def upload(client, path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Upload input changed: {path}")
    with Image.open(io.BytesIO(data)) as image:
        mime = MIME[image.format]
    response = client.post(
        "/pilot/buyer-grade", data={"crop": "maize"}, files={"image": (path.name, data, mime)}
    )
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--guard", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    guard = MaizeIdentityGuard.load(args.clip, args.guard, args.dino)
    models = PilotModels.load(maize_detector=args.detector, maize_identity=guard)
    with TestClient(create_app(models)) as client:
        maize = [
            {
                "id": r["sample_id"],
                "sha256": r["sha256"],
                "prediction": upload(client, args.phone.parent / r["image_path"], r["sha256"]),
            }
            for r in read_csv(args.phone)
            if r["split"] == "test"
        ]
        other = [
            {
                "image": r["image"],
                "crop": r["crop"],
                "sha256": r["sha256"],
                "prediction": upload(client, args.workspace / r["image"], r["sha256"]),
            }
            for r in read_csv(args.negatives)
        ]
    report = {
        "identity_version": guard.version,
        "detector_version": models.maize_detector.version,
        "maize_phone_uploads": len(maize),
        "wrong_crop_uploads": len(other),
        "maize_outcomes": dict(Counter(r["prediction"]["reason_code"] for r in maize)),
        "wrong_crop_outcomes": dict(Counter(r["prediction"]["reason_code"] for r in other)),
        "by_crop": {
            crop: dict(Counter(r["prediction"]["reason_code"] for r in other if r["crop"] == crop))
            for crop in sorted({r["crop"] for r in other})
        },
        "phone": maize,
        "negative": other,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"phone", "negative"}}, indent=2))


if __name__ == "__main__":
    main()
