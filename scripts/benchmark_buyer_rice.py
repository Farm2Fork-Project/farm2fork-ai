"""Validate the research visual grade on the public 1,600 px rice photo workflow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from benchmark_rice_sample import split_for_archive
from PIL import Image

from crop_grading.inference.buyer_grade import VisualEvidence, decide
from crop_grading.inference.rice_sample import RiceCalibration, RicePhotoError, estimate_buyer_photo


def estimate(path, calibration):
    try:
        with Image.open(path) as image:
            count, broken = estimate_buyer_photo(image, calibration)
    except RicePhotoError as exc:
        return None, None, str(exc)
    return broken / count, count, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = RiceCalibration.load(args.calibration)
    expected, validation, views = [], [], []
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        split = split_for_archive(row["archive"])
        if split == "train":
            continue
        path = args.manifest.parent / row["image_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Rice input changed: {path}")
        reference = int(row["Broken_Count"]) / int(row["Count"])
        share, count, reason = estimate(path, model)
        if split == "val" and share is not None:
            validation.append(abs(share - reference))
        elif split == "test":
            expected.append((row, reference, share, count, reason))
    if not validation:
        raise ValueError("No usable public calibration images")
    margin = float(np.quantile(validation, 0.9, method="higher"))
    for row, reference, share, count, reason in expected:
        reference_grade = decide(
            VisualEvidence("rice", "visible_broken_share", reference, 0, "reference", 1)
        ).grade
        result = (
            decide(
                VisualEvidence("rice", "visible_broken_share", share, margin, model.version, count)
            )
            if share is not None
            else None
        )
        views.append(
            {
                "id": row["ID"],
                "reference_grade": reference_grade,
                "reference_share": reference,
                "decision": asdict(result) if result else None,
                "retake": reason,
            }
        )
    graded = [row for row in views if row["decision"] and row["decision"]["grade"]]
    policy = {
        "model_version": model.version,
        "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
        "validation_photos": len(validation),
        "validation_error_margin": margin,
        "scope": "simulated guided public white-rice photos, JPEG quality 85 at 1600px",
    }
    report = {
        **policy,
        "test_photos": len(views),
        "graded": len(graded),
        "correct_grades": sum(r["decision"]["grade"] == r["reference_grade"] for r in graded),
        "reference_grade_counts": {
            g: sum(r["reference_grade"] == g for r in views) for g in "ABCD"
        },
        "predictions": views,
    }
    (args.output / "rice_policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    (args.output / "rice_grade_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2)
    )


if __name__ == "__main__":
    main()
