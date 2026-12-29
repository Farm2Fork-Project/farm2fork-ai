"""Compare the trained detector against the frozen grader on same-photo maize labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from train_buyer_kernels import score
from train_maize_detector import detection_matches, espol, phone_records

from crop_grading.inference.buyer_grade import CUT_POINTS
from crop_grading.inference.maize_detector import MaizeDetector
from crop_grading.inference.visible_kernels import KernelModel


def espol_rows(manifest):
    for name, frame, entries in espol(manifest)["test"]:
        boxes = [(box, category) for box, category, *_ in entries]
        yield (
            name,
            "espol-test",
            frame,
            sum(c != 2 for _, c in boxes),
            sum(c == 1 for _, c in boxes),
            boxes,
        )


def measure(records, detector, baseline):
    result = []
    for sample, group, frame, total, defective, objects in records:
        now = time.perf_counter()
        previous = score(frame, baseline)
        baseline_ms = (time.perf_counter() - now) * 1000
        start = time.perf_counter()
        detections = detector.detect(frame)
        decision = detector.grade(detections)
        elapsed = (time.perf_counter() - start) * 1000
        kernels = [d for d in detections if d.category != 2]
        match = detection_matches(detections, objects)
        matched_classes = [(detections[i].category, objects[j][1]) for i, j in match]
        share = defective / total
        result.append(
            {
                "sample": sample,
                "group": group,
                "reference_count": total,
                "reference_share": share,
                "reference_grade": "ABCD"[sum(share >= t for t in CUT_POINTS["maize"])],
                "candidate_count": len(kernels),
                "candidate_share": detector.defect_share(kernels) if kernels else None,
                "candidate_grade": decision.grade,
                "candidate_decision": asdict(decision),
                "matched_at_iou_50": len(match),
                "matched_quality_correct": sum(a == b for a, b in matched_classes),
                "reference_boxes": len(objects),
                "candidate_boxes": len(detections),
                "baseline": previous,
                "candidate_ms": elapsed,
                "baseline_ms": baseline_ms,
            }
        )
    return result


def grade_summary(predictions):
    def by_policy(candidate):
        accepted = [
            (
                row["candidate_grade"] if candidate else row["baseline"]["grade"],
                row["reference_grade"],
            )
            for row in predictions
        ]
        accepted = [(grade, ref) for grade, ref in accepted if grade is not None]
        shares = []
        count_errors = []
        for row in predictions:
            count = row["candidate_count"] if candidate else row["baseline"]["detected_count"]
            share = row["candidate_share"] if candidate else row["baseline"]["estimated_share"]
            if count is not None:
                count_errors.append(abs(count - row["reference_count"]))
            if share is not None:
                shares.append(abs(share - row["reference_share"]))
        return {
            "graded": len(accepted),
            "exact": sum(g == r for g, r in accepted),
            "severe": sum(abs("ABCD".index(g) - "ABCD".index(r)) >= 2 for g, r in accepted),
            "assigned_grades": dict(Counter(g for g, _ in accepted)),
            "grade_pairs": dict(Counter(f"{r}->{g}" for g, r in accepted)),
            "count_mae": statistics.mean(count_errors) if count_errors else None,
            "count_estimates": len(count_errors),
            "share_mae_pp": 100 * statistics.mean(shares) if shares else None,
            "share_estimates": len(shares),
            "p50_ms": statistics.median(
                row["candidate_ms" if candidate else "baseline_ms"] for row in predictions
            ),
        }

    if not predictions:
        raise ValueError("Cohort has no comparable photos")
    labeled = [r for r in predictions if r["reference_boxes"]]
    matched = sum(r["matched_at_iou_50"] for r in labeled)
    common_counts = [r for r in predictions if r["baseline"]["detected_count"] is not None]
    paired_count = {"photos": len(common_counts)}
    if common_counts:
        paired_count["candidate_mae"] = statistics.mean(
            abs(r["candidate_count"] - r["reference_count"]) for r in common_counts
        )
        paired_count["baseline_mae"] = statistics.mean(
            abs(r["baseline"]["detected_count"] - r["reference_count"]) for r in common_counts
        )
    return {
        "images": len(predictions),
        "groups": dict(Counter(r["group"] for r in predictions)),
        "reference_grades": dict(Counter(r["reference_grade"] for r in predictions)),
        "same_photo_count_comparison": paired_count,
        "candidate": by_policy(True),
        "baseline": by_policy(False),
        "candidate_box_f1_at_iou_50": 2
        * matched
        / sum(r["reference_boxes"] + r["candidate_boxes"] for r in labeled)
        if labeled
        else None,
        "candidate_matched_box_class_accuracy": sum(r["matched_quality_correct"] for r in labeled)
        / matched
        if matched
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--espol", type=Path)
    parser.add_argument("--phone", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    detector, baseline = MaizeDetector.load(args.model), KernelModel.load(args.baseline)
    cohorts = {}
    for key, manifest, reader in (
        ("espol", args.espol, espol_rows),
        ("phone", args.phone, phone_records),
    ):
        if manifest:
            predictions = measure(reader(manifest), detector, baseline)
            cohorts[key] = {
                "manifest": str(manifest),
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "summary": grade_summary(predictions),
                "predictions": predictions,
            }
    report = {
        "artifact_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "version": detector.version,
        "threshold": detector.threshold,
        "grade_margin": detector.margin,
        "cohorts": cohorts,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value["summary"] for key, value in cohorts.items()}, indent=2))


if __name__ == "__main__":
    main()
