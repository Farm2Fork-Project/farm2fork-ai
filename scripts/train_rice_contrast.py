"""Train and test a contrasting-surface white-rice model on paired public photos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from benchmark_rice_sample import phash, remove_cross_split_duplicates, split_for_archive
from PIL import Image, ImageOps
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from crop_grading.inference.buyer_grade import VisualEvidence, decide
from crop_grading.inference.rice_contrast import SCHEMA, ContrastRiceModel, analyze_contrast
from crop_grading.inference.rice_sample import (
    FEATURES,
    RiceCalibration,
    RicePhotoError,
    estimate_buyer_photo,
)

MODES = ("native_blue", "simulated_charcoal_1024", "simulated_green_1024")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def photo_variant(original, mode):
    if mode == "native_blue":
        return original
    small = original.copy()
    small.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    r, g, b = np.moveaxis(pixels, -1, 0)
    grain = ~((b - r >= 17) & (b - g >= 6) & (b >= 48)) & (r >= 39) & (g >= 38)
    new_color = (22, 22, 22) if mode == "simulated_charcoal_1024" else (31, 75, 54)
    output = np.where(grain[..., None], pixels, new_color).astype(np.uint8)
    encoded = io.BytesIO()
    Image.fromarray(output).save(encoded, "JPEG", quality=85)
    with Image.open(encoded) as frame:
        return frame.copy()


def attempt(photo):
    try:
        return analyze_contrast(photo), None
    except RicePhotoError as exc:
        return None, str(exc)


def extract(root, row):
    blob = (root / row["image_path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Input hash mismatch: {row['image_path']}")
    with Image.open(io.BytesIO(blob)) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    split = split_for_archive(row["archive"])
    modes = MODES[:2] if split == "train" else MODES
    return {
        **row,
        "split": split,
        "phash": phash(original),
        "variants": {mode: attempt(photo_variant(original, mode)) for mode in modes},
    }


def training_arrays(rows):
    items = [
        (geometry.vector(), int(r["Count"]), int(r["Broken_Count"]) / int(r["Count"]))
        for r in rows
        for geometry, _ in r["variants"].values()
        if geometry is not None
    ]
    vectors, counts, shares = zip(*items, strict=True)
    return np.stack(vectors), np.asarray([counts, shares]).T


def grade_for(share, count, margin, version):
    return decide(VisualEvidence("rice", "visible_broken_share", share, margin, version, count))


def predict(model, geometry, reason, sample_id, count, share):
    row = {
        "id": sample_id,
        "reference_count": count,
        "reference_share": share,
        "reference_grade": grade_for(share, count, 0, "reference").grade,
    }
    if reason:
        return {**row, "reason": reason, "estimate": None, "grade": None}
    try:
        predicted_count, predicted_share = model.estimate(geometry)
    except RicePhotoError as exc:
        return {
            **row,
            "reason": str(exc),
            "estimate": None,
            "grade": None,
            "visual_components": geometry.features["component_count"],
        }
    grade = grade_for(predicted_share, predicted_count, model.margin, model.version)
    return {
        **row,
        "reason": grade.reason_code,
        "estimate": predicted_share,
        "grade": grade.grade,
        "count": predicted_count,
        "decision": asdict(grade),
    }


def summarize(rows):
    measured = [r for r in rows if r["estimate"] is not None]
    graded = [r for r in rows if r["grade"] is not None]
    return {
        "photos": len(rows),
        "measured": len(measured),
        "graded": len(graded),
        "correct": sum(r["grade"] == r["reference_grade"] for r in graded) if graded else None,
        "two_or_more_grades_off": sum(
            abs("ABCD".index(r["grade"]) - "ABCD".index(r["reference_grade"])) >= 2 for r in graded
        )
        if graded
        else None,
        "grade_pairs": dict(Counter(f"{r['reference_grade']}->{r['grade']}" for r in graded)),
        "reference_grades": dict(Counter(r["reference_grade"] for r in rows)),
        "count_mae": float(np.mean([abs(r["count"] - r["reference_count"]) for r in measured]))
        if measured
        else None,
        "share_mae_pp": float(
            100 * np.mean([abs(r["estimate"] - r["reference_share"]) for r in measured])
        )
        if measured
        else None,
        "reasons": dict(Counter(r["reason"] for r in rows)),
    }


def compare_old(manifest, test, path, policy):
    old = RiceCalibration.load(path)
    margin = json.loads(policy.read_text(encoding="utf-8"))["validation_error_margin"]
    rows = []
    for r in test:
        count, truth = int(r["Count"]), int(r["Broken_Count"]) / int(r["Count"])
        row = {
            "id": r["ID"],
            "reference_count": count,
            "reference_share": truth,
            "reference_grade": grade_for(truth, count, 0, "reference").grade,
        }
        try:
            with Image.open(manifest.parent / r["image_path"]) as frame:
                n, broken = estimate_buyer_photo(frame, old)
        except RicePhotoError as exc:
            rows.append({**row, "reason": str(exc), "estimate": None, "grade": None})
            continue
        grade = grade_for(broken / n, n, margin, old.version)
        rows.append(
            {
                **row,
                "reason": grade.reason_code,
                "estimate": broken / n,
                "grade": grade.grade,
                "count": n,
            }
        )
    return rows


def independent_rows(path, model):
    results = []
    for row in read_csv(path):
        source = path.parent / row["image_path"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"External source changed: {source}")
        with Image.open(source) as image:
            geometry, reason = attempt(image)
        n = int(row["total_count"])
        results.append(
            predict(model, geometry, reason, row["sample_id"], n, int(row["affected_count"]) / n)
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--africarice", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--old-model", type=Path, required=True)
    parser.add_argument("--old-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_rows = read_csv(args.africarice)
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(lambda row: extract(args.africarice.parent, row), source_rows))
    excluded = remove_cross_split_duplicates(rows)
    train, val, test = (
        [r for r in rows if r["split"] == split] for split in ("train", "val", "test")
    )
    x, y = training_arrays(train)
    vx, vy = training_arrays(val)
    scaler = StandardScaler().fit(x)
    reg = {
        alpha: Ridge(alpha=alpha).fit(scaler.transform(x), y) for alpha in (0.03, 0.3, 3.0, 30.0)
    }
    scores = {
        alpha: float(
            np.abs(np.clip(model.predict(scaler.transform(vx))[:, 1], 0, 1) - vy[:, 1]).mean()
        )
        for alpha, model in reg.items()
    }
    alpha = min(scores, key=scores.get)
    chosen = reg[alpha]

    def observed(name):
        low, high = np.quantile(x[:, FEATURES.index(name)], (0.02, 0.98))
        padding = float(high - low) * 0.20
        return [float(max(0, low - padding)), float(high + padding)]

    source_sha = hashlib.sha256(args.africarice.read_bytes()).hexdigest()
    weights_sha = hashlib.sha256(chosen.coef_.tobytes()).hexdigest()
    artifact = {
        "schema": SCHEMA,
        "version": f"rice-contrast-v2-{weights_sha[:10]}",
        "features": list(FEATURES),
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": chosen.coef_.tolist(),
        "intercept": chosen.intercept_.tolist(),
        "margin": 1.0,
        "component_range": observed("component_count"),
        "area_range": observed("foreground_share"),
    }
    path = args.output / "rice_contrast.json"
    path.write_text(json.dumps(artifact, indent=2) + "\n")
    model = ContrastRiceModel.load(path)

    def predictions(cohort, mode):
        return [
            predict(
                model,
                *r["variants"][mode],
                r["ID"],
                int(r["Count"]),
                int(r["Broken_Count"]) / int(r["Count"]),
            )
            for r in cohort
        ]

    validation = [
        [r for r in predictions(val, mode) if r["estimate"] is not None] for mode in MODES
    ]
    errors = {}
    for run in validation:
        for r in run:
            errors[r["id"]] = max(
                errors.get(r["id"], 0.0), abs(r["estimate"] - r["reference_share"])
            )
    if not errors:
        raise ValueError("No valid contrasting rice calibration photos")
    artifact["margin"] = float(np.quantile(list(errors.values()), 0.9, method="higher"))
    path.write_text(json.dumps(artifact, indent=2) + "\n")
    model = ContrastRiceModel.load(path)
    cohorts = {mode: predictions(test, mode) for mode in MODES}
    cohorts["old_native_blue"] = compare_old(args.africarice, test, args.old_model, args.old_policy)
    cohorts["external_controlled_real"] = independent_rows(args.external, model)
    report = {
        "version": model.version,
        "selected_alpha": alpha,
        "validation_share_mae_by_alpha": scores,
        "grade_margin": model.margin,
        "independent_validation_images_for_margin": len(errors),
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "duplicate_exclusions": excluded,
        "africarice_sha256": source_sha,
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "summary": {key: summarize(rows) for key, rows in cohorts.items()},
        "predictions": cohorts,
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
