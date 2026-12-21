"""Compare maize defect heads with the same frozen box detector."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from train_maize_detector import detection_matches, phone_records, read_csv

from crop_grading.inference.buyer_grade import CUT_POINTS
from crop_grading.inference.maize_detector import MIN_GRAINS, MaizeDetector


def predict(model, frame, objects):
    start = time.perf_counter()
    detections = model.detect(frame)
    decision = model.grade(detections)
    elapsed = (time.perf_counter() - start) * 1_000
    kernels = [d for d in detections if d.category != 2]
    matches = detection_matches(kernels, objects)
    return {
        "detected_count": len(kernels),
        "estimated_fraction": model.defect_share(kernels) if kernels else None,
        "grade": decision.grade,
        "reason_code": decision.reason_code,
        "latency_ms": elapsed,
        "matched_kernels": [
            {"expected": objects[j][1], "estimated_defect_score": kernels[i].defect_probability}
            for i, j in matches
        ],
    }


def summarize(rows, key):
    grades = [(row[key]["grade"], row["reference_grade"]) for row in rows if row[key]["grade"]]
    matched = [kernel for row in rows for kernel in row[key]["matched_kernels"]]
    labels = [kernel["expected"] for kernel in matched]
    values = [kernel["estimated_defect_score"] for kernel in matched]
    estimates = [row for row in rows if row[key]["estimated_fraction"] is not None]
    return {
        "photos": len(rows),
        "graded": len(grades),
        "correct_grades": sum(predicted == expected for predicted, expected in grades),
        "severe_grade_errors": sum(abs("ABCD".index(g) - "ABCD".index(r)) >= 2 for g, r in grades),
        "grade_pairs": dict(Counter(f"{expected}->{predicted}" for predicted, expected in grades)),
        "reasons": dict(Counter(row[key]["reason_code"] for row in rows)),
        "mean_abs_share_error_pp": 100
        * statistics.mean(
            abs(row[key]["estimated_fraction"] - row["reference_share"]) for row in estimates
        )
        if estimates
        else None,
        "mean_abs_count_error": statistics.mean(
            abs(row[key]["detected_count"] - row["reference_count"]) for row in rows
        ),
        "matched_kernels": len(labels),
        "matched_defect_auc": float(roc_auc_score(labels, values))
        if len(set(labels)) == 2
        else None,
        "local_cpu_p50_ms": statistics.median(row[key]["latency_ms"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--phone", type=Path, required=True)
    parser.add_argument(
        "--used",
        type=Path,
        action="append",
        default=[],
        help="Reject test overlap with these manifests",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohorts = [row for row in read_csv(args.phone) if row["split"] == "test"]
    for path in args.used:
        prior = [
            row
            for row in read_csv(path)
            if path.resolve() != args.phone.resolve() or row["split"] != "test"
        ]
        for column in ("group_id", "sample_id", "sha256", "original_sha256"):
            earlier = {row.get(column) for row in prior} - {None, ""}
            if earlier & {row.get(column) for row in cohorts}:
                raise ValueError(f"Holdout overlaps with {path} at {column}")
    models = {"texture": MaizeDetector.load(args.texture), "patch": MaizeDetector.load(args.patch)}
    base, candidate = models["texture"], models["patch"]
    base_detector = base.network.state_dict()
    patch_detector = candidate.network.state_dict()
    if base.threshold != candidate.threshold or any(
        not torch.equal(value, patch_detector[name]) for name, value in base_detector.items()
    ):
        raise ValueError("The comparison requires identical box detector weights and thresholds")
    rows = []
    for sample, group, frame, total, affected, objects in phone_records(args.phone):
        truth = affected / total
        estimates = {key: predict(model, frame, objects) for key, model in models.items()}
        if estimates["texture"]["detected_count"] != estimates["patch"]["detected_count"]:
            raise ValueError(f"Box detector changed for {sample}")
        rows.append(
            {
                "sample": sample,
                "group": group,
                "reference_count": total,
                "reference_share": truth,
                "reference_grade": "ABCD"[sum(truth >= t for t in CUT_POINTS["maize"])],
                **estimates,
            }
        )
    if not rows:
        raise ValueError("No labeled test images")
    eligible = [r for r in rows if r["patch"]["detected_count"] >= MIN_GRAINS]
    report = {
        "manifest_sha256": hashlib.sha256(args.phone.read_bytes()).hexdigest(),
        "texture_sha256": hashlib.sha256(args.texture.read_bytes()).hexdigest(),
        "patch_sha256": hashlib.sha256(args.patch.read_bytes()).hexdigest(),
        "versions": {key: model.version for key, model in models.items()},
        "box_detector_weights_identical": True,
        "groups": dict(Counter(row["group"] for row in rows)),
        "reference_grade_counts": dict(Counter(row["reference_grade"] for row in rows)),
        "reference_at_least_ten": sum(r["reference_count"] >= MIN_GRAINS for r in rows),
        "detected_at_least_ten": len(eligible),
        "summary": {key: summarize(rows, key) for key in models},
        "eligible_summary": {key: summarize(eligible, key) for key in models} if eligible else {},
        "rows": rows,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
