"""Compare a capture-augmented rice calibration with the original public-data pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_rice_sample import capture_checks, fit, measure, split_for_archive, target
from PIL import Image, ImageEnhance, ImageFilter

from crop_grading.inference.rice_sample import RiceCalibration, RicePhotoError, analyze_photo

VARIANTS = ("source_png", "mobile_jpeg_1600", "jpeg_2048", "dim_jpeg_2048", "blurred_jpeg_2048")


def capture_variant(image, name):
    if name == "source_png":
        return analyze_photo(image)
    size = 1600 if name == "mobile_jpeg_1600" else 2048
    scaled = image.copy()
    scaled.thumbnail((size, size), Image.Resampling.LANCZOS)
    if name == "dim_jpeg_2048":
        scaled = ImageEnhance.Brightness(scaled).enhance(0.72)
    if name == "blurred_jpeg_2048":
        scaled = scaled.filter(ImageFilter.GaussianBlur(2.0))
    buffer = io.BytesIO()
    scaled.save(buffer, format="JPEG", quality=85)
    with Image.open(buffer) as compressed:
        return analyze_photo(compressed)


def read_views(root, row):
    data = (root / row["image_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image checksum does not match: {row['image_path']}")
    views = []
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        for name in VARIANTS:
            try:
                sample = capture_variant(image, name)
                reason = None
            except RicePhotoError as exc:
                sample, reason = None, str(exc)
            views.append(
                {
                    **row,
                    "split": split_for_archive(row["archive"]),
                    "variant": name,
                    "geometry": sample,
                    "reason": reason,
                }
            )
    return views


def compare(rows, models):
    results, predictions = {}, []
    for name in VARIANTS:
        images = [row for row in rows if row["variant"] == name]
        results[name] = {}
        for model in models:
            accepted, estimates = [], []
            for row in images:
                geometry = row["geometry"]
                prediction = (
                    model.estimate(geometry) if geometry and model.applicable(geometry) else None
                )
                if prediction is not None:
                    accepted.append(row)
                    estimates.append(prediction)
                predictions.append(
                    {
                        "id": row["ID"],
                        "variant": name,
                        "model": model.version,
                        "reference_total": int(row["Count"]),
                        "reference_broken": int(row["Broken_Count"]),
                        "estimated_total": prediction[0] if prediction else None,
                        "estimated_broken": prediction[1] if prediction else None,
                        "review_reason": None
                        if prediction
                        else (row["reason"] or "outside_public_calibration_range"),
                    }
                )
            metrics = measure(target(accepted), np.asarray(estimates)) if accepted else None
            results[name][model.version] = {
                "images": len(images),
                "coverage": len(accepted) / len(images),
                "metrics_on_accepted": metrics,
            }
    return results, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--original-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phone-diagnostic", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    data = args.manifest.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    original = json.loads((args.original_run / "results.json").read_text(encoding="utf-8"))
    if digest != original["protocol"]["manifest_sha256"]:
        raise ValueError("Original benchmark and capture comparison must use the same manifest")
    excluded = {row["sample"] for row in original["duplicate_exclusions"]}
    sources = [
        row for row in csv.DictReader(io.StringIO(data.decode())) if row["ID"] not in excluded
    ]
    views = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, batch in enumerate(
            pool.map(partial(read_views, args.manifest.parent), sources), 1
        ):
            views.extend(batch)
            if index % 20 == 0:
                print(
                    f"Verified and extracted capture variants for {index}/{len(sources)} photos",
                    flush=True,
                )
    train, val = (
        [row for row in views if row["split"] == split and row["geometry"] is not None]
        for split in ("train", "val")
    )
    test = [row for row in views if row["split"] == "test"]
    artifact = output / "rice_calibration.json"
    model, scores = fit(train, val, artifact, digest)
    original_model = RiceCalibration.load(args.original_run / "rice_calibration.json")
    comparison, predictions = compare(test, (original_model, model))
    result = {
        "scope": "Exploratory public-data capture adaptation. Same archives previously diagnosed.",
        "manifest_sha256": digest,
        "augmented_model": model.version,
        "original_model": original_model.version,
        "training_views": len(train),
        "training_photos": len({row["ID"] for row in train}),
        "validation_views": len(val),
        "validation_photos": len({row["ID"] for row in val}),
        "test_photos": len({row["ID"] for row in test}),
        "validation_alpha_scores": scores,
        "variants": comparison,
        "phone_capture_diagnostic": capture_checks(args.phone_diagnostic, model),
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (output / "capture_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
