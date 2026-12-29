"""Test the frozen buyer grader on source-labeled image and reference pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from buyer_grade_pilot import CROPS, PilotModels, assess
from fastapi import HTTPException

from crop_grading.inference.buyer_grade import CUT_POINTS

REQUIRED_COLUMNS = {
    "sample_id",
    "crop",
    "image_path",
    "sha256",
    "source",
    "source_url",
    "group_id",
    "split",
    "capture",
    "reference_kind",
    "reference_label",
    "total_count",
    "affected_count",
}


def file_hash(path):
    with path.open("rb") as handle:
        return (
            hashlib.file_digest(handle, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(handle.read()).hexdigest()
        )


def read_manifest(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing manifest columns in {path}")
        return list(reader)


def reference(row):
    kind, label, crop = row["reference_kind"], row["reference_label"], row["crop"]
    counted = {"visible_count", "controlled_kernel_condition_count_proxy"}
    if kind in counted or kind == "nominal_count_fraction":
        if kind in counted:
            total, affected = int(row["total_count"]), int(row["affected_count"])
            if total <= 0 or not 0 <= affected <= total:
                raise ValueError(f"Invalid visible count reference for {row['sample_id']}")
            share = affected / total
        else:
            share = float(row["reference_share"])
        if crop == "mango" or not math.isfinite(share) or not 0 <= share <= 1:
            raise ValueError(f"Invalid count share for {row['sample_id']}")
        return "ABCD"[sum(share >= edge for edge in CUT_POINTS[crop])], share
    if kind == "ordinal_grade":
        if label not in {"A", "B", "C", "D"}:
            raise ValueError(f"Invalid grade reference for {row['sample_id']}")
        return label, None
    if not kind or not label:
        raise ValueError(f"Missing source reference for {row['sample_id']}")
    return None, None


def predict(manifests, models, exclusions, splits, root):
    seen_hashes = set(exclusions)
    seen_ids, outcomes, skipped = set(), [], []
    for manifest in manifests:
        parent = manifest.resolve().parent
        for row in read_manifest(manifest):
            if row["split"] not in splits:
                continue
            crop, source, group, sample = (
                row[k] for k in ("crop", "source", "group_id", "sample_id")
            )
            key = source, sample
            if (
                crop not in CROPS
                or not all((source, group, sample, row["source_url"]))
                or key in seen_ids
            ):
                raise ValueError(f"Invalid or duplicate sample identity {key} in {manifest}")
            seen_ids.add(key)
            path = (parent / row["image_path"]).resolve()
            if not path.is_relative_to(parent):
                raise ValueError(f"Image path escapes manifest directory: {path}")
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if row["sha256"].casefold() != digest:
                raise ValueError(f"Image checksum mismatch: {path}")
            if digest in seen_hashes:
                skipped.append({"source": source, "sample_id": sample, "sha256": digest})
                continue
            seen_hashes.add(digest)
            grade, share = reference(row)
            try:
                result = assess(data, crop, models)
            except HTTPException as exc:
                result = {
                    "status": "invalid_upload",
                    "grade": None,
                    "reason_code": str(exc.status_code),
                    "reason": exc.detail,
                }
            outcomes.append(
                {
                    **row,
                    "image_path": str(path.relative_to(root))
                    if path.is_relative_to(root)
                    else str(path),
                    "pilot_reference_grade": grade,
                    "pilot_reference_share": share,
                    "prediction": result,
                }
            )
    return outcomes, skipped


def summary(outcomes):
    grouped = defaultdict(list)
    for row in outcomes:
        grouped[row["crop"], row["source"], row["reference_kind"]].append(row)
    stats = []
    for (crop, source, kind), rows in sorted(grouped.items()):
        accepted = [r for r in rows if r["prediction"]["grade"] is not None]
        comparable = [r for r in accepted if r["pilot_reference_grade"] is not None]
        grade_distances = [
            abs("ABCD".index(r["prediction"]["grade"]) - "ABCD".index(r["pilot_reference_grade"]))
            for r in comparable
        ]
        errors = []
        for r in rows:
            estimate = r["prediction"].get("evidence")
            share = r["pilot_reference_share"]
            if estimate and share is not None:
                errors.append(abs(estimate["value"] - share))
        stats.append(
            {
                "crop": crop,
                "source": source,
                "reference_kind": kind,
                "images": len(rows),
                "reported_groups": len({r["group_id"] for r in rows}),
                "graded": len(accepted),
                "graded_with_comparable_reference": len(comparable),
                "exact_matches": grade_distances.count(0) if grade_distances else None,
                "errors_two_grades_or_more": sum(d >= 2 for d in grade_distances)
                if grade_distances
                else None,
                "reference_grade_counts": dict(
                    Counter(r["pilot_reference_grade"] for r in rows if r["pilot_reference_grade"])
                ),
                "source_label_counts": dict(Counter(r["reference_label"] for r in rows)),
                "estimates_with_comparable_share": len(errors),
                "share_mae_pp": round(100 * sum(errors) / len(errors), 4) if errors else None,
                "outcomes": dict(Counter(r["prediction"]["reason_code"] for r in rows)),
                "predicted_grade_counts": dict(Counter(r["prediction"]["grade"] for r in accepted)),
            }
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--old-images", type=Path, action="append", default=[])
    parser.add_argument("--split", action="append", help="Included split label(s), default test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if not all(root.is_dir() for root in args.old_images):
        parser.error("An earlier-image directory is missing")
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ""}
    old_files = [
        path
        for root in args.old_images
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    ]
    previous_hashes = {file_hash(path) for path in old_files}
    models = PilotModels.load()
    splits = args.split or ["test"]
    results, skipped = predict(args.manifest, models, previous_hashes, splits, Path.cwd())
    if not results:
        parser.error("No new images in the specified splits")
    report = {
        "scope": "Frozen buyer pilot on public, source-labeled photos. Exact hash exclusion only.",
        "splits": splits,
        "models": {crop: getattr(models, crop).version for crop in CROPS},
        "earlier_image_files_checked": len(old_files),
        "manifest_sha256": {str(path): file_hash(path) for path in args.manifest},
        "skipped_identical_files": skipped,
        "summary": summary(results),
        "predictions": results,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
