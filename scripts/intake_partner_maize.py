"""Stage a group-separated maize dataset and score a blind whole-photo benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from crop_grading.inference.buyer_grade import CUT_POINTS, RUBRIC_VERSION

PHOTO_FIELDS = ("photo_id", "sample_id", "lot_id", "capture_group_id", "image_path", "capture")
REFERENCE_FIELDS = (
    "sample_id",
    "lot_id",
    "reference_record_id",
    "reference_kind",
    "reference_label",
    "reference_method",
    "total_count",
    "affected_count",
    "mass_fraction",
)
BLIND_FIELDS = ("blind_id", "crop", "image_path", "sha256")
PREDICTION_FIELDS = (
    "blind_id",
    "sha256",
    "model_sha256",
    "model_version",
    "rubric_version",
    "status",
    "grade",
    "reason_code",
    "estimated_share",
)
LABEL_FIELDS = (
    "blind_id",
    "sha256",
    *PHOTO_FIELDS[:4],
    "reference_record_id",
    "reference_kind",
    "reference_label",
    "reference_method",
    "total_count",
    "affected_count",
    "mass_fraction",
)
KINDS = ("visible_count", "source_inspection", "source_mass_fraction")
FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(fields).issubset(reader.fieldnames):
            raise ValueError(f"{path} requires columns {', '.join(fields)}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path} contains duplicate column names")
        result = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path} has a malformed row at line {reader.line_num}")
            result.append({key: value.strip() for key, value in row.items()})
        return result


def csv_out(path: Path, fields: tuple[str, ...], records: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def json_out(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def required(row: dict, fields: tuple[str, ...], context: str) -> None:
    for key in fields:
        if not row[key]:
            raise ValueError(f"{context} requires {key}")


def reference_count(row: dict) -> tuple[float | None, str | None]:
    if row["reference_kind"] != "visible_count":
        return None, None
    count, affected = int(row["total_count"]), int(row["affected_count"])
    if count <= 0 or not 0 <= affected <= count:
        raise ValueError(f"Invalid reference counts for {row['sample_id']}")
    share = affected / count
    return share, "ABCD"[sum(share >= edge for edge in CUT_POINTS["maize"])]


def reference_index(path: Path) -> dict[str, dict]:
    by_sample, records = {}, set()
    for row in rows(path, REFERENCE_FIELDS):
        required(row, REFERENCE_FIELDS[:6], "Reference row")
        sample, record = row["sample_id"].casefold(), row["reference_record_id"].casefold()
        if sample in by_sample or record in records:
            raise ValueError(f"Duplicate sample or reference record for {row['sample_id']}")
        kind = row["reference_kind"]
        if kind not in KINDS:
            raise ValueError(f"Unknown reference kind {kind!r} for {row['sample_id']}")
        if kind == "visible_count":
            reference_count(row)
        elif row["total_count"] or row["affected_count"]:
            raise ValueError(f"Count columns are reserved for visible_count: {row['sample_id']}")
        if kind == "source_mass_fraction" and not 0 <= float(row["mass_fraction"]) <= 1:
            raise ValueError(f"Invalid mass fraction for {row['sample_id']}")
        by_sample[sample] = row
        records.add(record)
    return by_sample


def image_bytes(root: Path, relative: str) -> bytes:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Image path must stay inside the photo root: {relative}")
    with path.open("rb") as handle:
        data = handle.read(24 * 1024 * 1024 + 1)
    if len(data) > 24 * 1024 * 1024:
        raise ValueError(f"Image exceeds the research upload byte limit: {relative}")
    return data


def photo_index(path: Path, root: Path, references: dict, known: set[str]) -> list[dict]:
    result, tracked, known = [], set(), known.copy()
    for row in rows(path, PHOTO_FIELDS):
        required(row, PHOTO_FIELDS, "Photo row")
        photo_id, sample, lot = (row[key].casefold() for key in PHOTO_FIELDS[:3])
        if photo_id in tracked:
            raise ValueError(f"Duplicate photo ID: {row['photo_id']}")
        reference = references.get(sample)
        if reference is None or reference["lot_id"].casefold() != lot:
            raise ValueError(f"Photo has no matching sample and lot reference: {row['photo_id']}")
        data = image_bytes(root, row["image_path"])
        hashed = digest(data)
        if row.get("sha256") and row["sha256"].casefold() != hashed:
            raise ValueError(f"Photo SHA-256 mismatch: {row['photo_id']}")
        if hashed in known:
            raise ValueError(f"Duplicate or previously used photo bytes: {row['photo_id']}")
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in FORMATS or image.width * image.height > 24_000_000:
                raise ValueError(
                    f"Photo format or dimensions exceed pilot limits: {row['photo_id']}"
                )
            suffix = FORMATS[image.format]
            image.load()
        result.append(
            {
                **row,
                **{key: reference[key] for key in REFERENCE_FIELDS[2:]},
                "sha256": hashed,
                "suffix": suffix,
            }
        )
        known.add(hashed)
        tracked.add(photo_id)
    unused = references.keys() - {row["sample_id"].casefold() for row in result}
    if unused:
        raise ValueError(f"{len(unused)} references have no matching photo")
    return result


def split_components(photos: list[dict], seed: str, ratio: float) -> tuple[set[int], int, int]:
    parents: dict[tuple[str, str], tuple[str, str]] = {}

    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for photo in photos:
        lot, capture = [
            root((key, photo[key].casefold())) for key in ("lot_id", "capture_group_id")
        ]
        parents[max(lot, capture)] = min(lot, capture)
    keys = [root(("lot_id", photo["lot_id"].casefold())) for photo in photos]
    unique = sorted(set(keys), key=lambda key: digest(repr((seed, key)).encode()))
    if len(unique) < 2:
        raise ValueError("A blind split needs at least two independent lot and capture components")
    count = max(1, min(len(unique) - 1, round(len(unique) * ratio)))
    holdout = set(unique[:count])
    return {i for i, key in enumerate(keys) if key in holdout}, len(unique) - count, count


def stage(args) -> None:
    if not 0 < args.test_ratio < 1:
        raise ValueError("The test ratio must be between zero and one")
    used_hashes = {
        row[key].casefold()
        for manifest in args.used
        for row in rows(manifest, ("sha256",))
        for key in ("sha256", "original_sha256")
        if row.get(key)
    }
    root = args.photo_root.resolve()
    photos = sorted(
        photo_index(args.photos, root, reference_index(args.references), used_hashes),
        key=lambda row: row["photo_id"].casefold(),
    )
    holdout, training_groups, holdout_groups = split_components(photos, args.seed, args.test_ratio)
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        package = Path(temp) / "package"
        for folder in ("blind/images", "development/images", "private"):
            (package / folder).mkdir(parents=True)
        blind, development, key = [], [], []
        for i, photo in enumerate(photos):
            is_holdout = i in holdout
            folder = "blind" if is_holdout else "development"
            photo_key = digest(f"{args.seed}:{photo['sha256']}".encode())
            relative = f"images/{photo_key}{photo['suffix']}"
            data = image_bytes(root, photo["image_path"])
            if digest(data) != photo["sha256"]:
                raise ValueError(f"Photo changed during staging: {photo['photo_id']}")
            (package / folder / relative).write_bytes(data)
            record = {**photo, "blind_id": photo_key, "crop": "maize", "image_path": relative}
            if is_holdout:
                blind.append(record)
                key.append(record)
            else:
                development.append(record)
        csv_out(
            package / "blind" / "manifest.csv",
            BLIND_FIELDS,
            sorted(blind, key=lambda r: r["blind_id"]),
        )
        csv_out(
            package / "development" / "manifest.csv",
            (*BLIND_FIELDS, *LABEL_FIELDS[2:], "capture"),
            development,
        )
        csv_out(package / "private" / "holdout-key.csv", LABEL_FIELDS, key)
        report = {
            "source": args.source,
            "photos_sha256": digest(args.photos.read_bytes()),
            "references_sha256": digest(args.references.read_bytes()),
            "blind_manifest_sha256": digest((package / "blind" / "manifest.csv").read_bytes()),
            "holdout_key_sha256": digest((package / "private" / "holdout-key.csv").read_bytes()),
            "split_seed": args.seed,
            "target_holdout_fraction_by_component": args.test_ratio,
            "development_photos": len(development),
            "holdout_photos": len(blind),
            "development_components": training_groups,
            "holdout_components": holdout_groups,
            "previous_sha256_exclusions": len(used_hashes),
            "reference_kinds": dict(Counter(row["reference_kind"] for row in photos)),
        }
        json_out(package / "private" / "intake.json", report)
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        package.rename(args.output)
    print(json.dumps(report, indent=2))


def predict(args) -> None:
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    from buyer_grade_pilot import PilotModels, assess

    model_sha = digest(args.model.read_bytes())
    models = PilotModels.load(maize_detector=args.model)
    records, seen = [], set()
    for row in rows(args.blind, BLIND_FIELDS):
        required(row, BLIND_FIELDS, "Blind row")
        if row["crop"] != "maize" or row["blind_id"] in seen:
            raise ValueError("Expected unique blind IDs for maize")
        seen.add(row["blind_id"])
        data = image_bytes(args.blind.parent.resolve(), row["image_path"])
        if digest(data) != row["sha256"]:
            raise ValueError(f"Blind image SHA-256 mismatch: {row['blind_id']}")
        result = assess(data, "maize", models)
        evidence = result.get("evidence")
        records.append(
            {
                **row,
                **result,
                "model_sha256": model_sha,
                "model_version": models.maize_detector.version,
                "estimated_share": evidence.get("value") if evidence else None,
            }
        )
    if not records or model_sha != digest(args.model.read_bytes()):
        raise ValueError("Blind manifest is empty or the model changed during prediction")
    csv_out(args.output, PREDICTION_FIELDS, records)


def score(args) -> None:
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    if digest(args.key.read_bytes()) != receipt["holdout_key_sha256"]:
        raise ValueError("Holdout key does not match the frozen intake receipt")
    key = {row["blind_id"]: row for row in rows(args.key, LABEL_FIELDS)}
    predictions = rows(args.predictions, PREDICTION_FIELDS)
    if len(predictions) != len(key) or {row["blind_id"] for row in predictions} != key.keys():
        raise ValueError("Predictions must contain exactly one row for every frozen holdout photo")
    versions = {
        (row["model_sha256"], row["model_version"], row["rubric_version"]) for row in predictions
    }
    if len(versions) != 1:
        raise ValueError("Expected one frozen model and rubric for all photos")
    model_sha, model_version, rubric = versions.pop()
    if (
        not re.fullmatch(r"[0-9a-f]{64}", model_sha)
        or not model_version
        or rubric != RUBRIC_VERSION
    ):
        raise ValueError(
            "One frozen model and the current count rubric must be used for all photos"
        )
    if args.expected_model_sha256 and args.expected_model_sha256.casefold() != model_sha:
        raise ValueError("Predictions do not use the expected frozen model SHA-256")
    paired, errors, exact, severe = [], [], 0, 0
    accepted, comparable, valid_statuses = 0, 0, ("retake", "graded")
    for prediction in predictions:
        expected = key[prediction["blind_id"]]
        if expected["sha256"] != prediction["sha256"]:
            raise ValueError(f"Prediction image SHA-256 mismatch: {prediction['blind_id']}")
        status, grade = prediction["status"], prediction["grade"]
        if (
            status not in valid_statuses
            or (status == "graded") != (grade in {"A", "B", "C", "D"})
            or (status == "retake" and grade)
        ):
            raise ValueError(f"Invalid holdout decision: {prediction['blind_id']}")
        reference_share, reference_grade = reference_count(expected)
        estimate = float(prediction["estimated_share"]) if prediction["estimated_share"] else None
        if estimate is not None and (not math.isfinite(estimate) or not 0 <= estimate <= 1):
            raise ValueError(f"Invalid visible share: {prediction['blind_id']}")
        if reference_share is not None and estimate is not None:
            errors.append(abs(reference_share - estimate))
        if grade:
            accepted += 1
            if reference_grade:
                comparable += 1
                distance = abs("ABCD".index(grade) - "ABCD".index(reference_grade))
                exact += distance == 0
                severe += distance >= 2
        paired.append(
            {
                **prediction,
                "reference_kind": expected["reference_kind"],
                "reference_share": reference_share,
                "reference_grade": reference_grade,
            }
        )
    report = {
        "model": {"sha256": model_sha, "version": model_version, "rubric": rubric},
        "predictions_sha256": digest(args.predictions.read_bytes()),
        "photos": len(paired),
        "assigned_grades": accepted,
        "grade_coverage": accepted / len(paired),
        "count_comparable_grades": comparable,
        "exact_grade_matches": exact if comparable else None,
        "errors_two_grades_or_more": severe if comparable else None,
        "photos_with_comparable_share": len(errors),
        "share_mae_pp": 100 * sum(errors) / len(errors) if errors else None,
        "reference_kinds": dict(Counter(row["reference_kind"] for row in paired)),
        "rows": paired,
    }
    json_out(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    for flag in ("photos", "references", "photo-root"):
        staging.add_argument(f"--{flag}", type=Path, required=True)
    staging.add_argument("--source", required=True)
    staging.add_argument("--seed", default="farm2fork-maize-2026")
    staging.add_argument("--test-ratio", type=float, default=0.30)
    staging.add_argument("--used", type=Path, action="append", default=[])
    scoring = commands.add_parser("score")
    for flag in ("key", "receipt", "predictions"):
        scoring.add_argument(f"--{flag}", type=Path, required=True)
    scoring.add_argument("--expected-model-sha256")
    predicting = commands.add_parser("predict")
    predicting.add_argument("--blind", type=Path, required=True)
    predicting.add_argument("--model", type=Path, required=True)
    for command, action in ((staging, stage), (predicting, predict), (scoring, score)):
        command.add_argument("--output", type=Path, required=True)
        command.set_defaults(action=action)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
