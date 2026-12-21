"""Benchmark and export the public-data-only white-rice measurement pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version
from scipy import __version__ as scipy_version
from scipy.fft import dctn
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from crop_grading.inference.rice_sample import (
    FEATURES,
    SCHEMA,
    TARGETS,
    RiceCalibration,
    RicePhotoError,
    analyze_photo,
)

# Hold out original packaged archive groups before inspecting their scores.
# The public manifest does not identify physical lots.
TEST_ARCHIVES = {"003", "008"}
VALIDATION_ARCHIVES = {"007"}
ALPHAS = (0.03, 0.3, 3.0, 30.0)
LABEL_COLUMNS = ("Count", "Broken_Count")


def split_for_archive(archive: str) -> str:
    number = archive.rsplit("-", 1)[-1].removesuffix(".zip")
    if number in TEST_ARCHIVES:
        return "test"
    if number in VALIDATION_ARCHIVES:
        return "val"
    return "train"


def phash(image: Image.Image) -> int:
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), float)
    low = dctn(pixels, norm="ortho")[:8, :8].ravel()[1:]
    return sum(int(bit) << i for i, bit in enumerate(low > np.median(low)))


def extract(root: Path, row: dict) -> dict:
    path = root / row["image_path"]
    start = perf_counter()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image checksum mismatch: {path}")
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        perceptual_hash = phash(image)
        try:
            geometry = analyze_photo(image)
            reason = None
        except RicePhotoError as exc:
            geometry, reason = None, str(exc)
    return {
        **row,
        "split": split_for_archive(row["archive"]),
        "phash": perceptual_hash,
        "geometry": geometry,
        "reason": reason,
        "ms": (perf_counter() - start) * 1000,
    }


def remove_cross_split_duplicates(items: list[dict]) -> list[dict]:
    """Keep higher-priority split members when detectable duplicates cross splits."""
    kept, removed = [], []
    # Repeated exact label vectors can be evidence of repeated reference samples.
    reference_fields = (
        "Count",
        "Broken_Count",
        "Long_Count",
        "Medium_Count",
        "Black_Count",
        "Chalky_Count",
        "Red_Count",
        "Yellow_Count",
        "Green_Count",
        "WK_Length_Average",
        "WK_Width_Average",
        "WK_LW_Ratio_Average",
        "Average_L",
        "Average_a",
        "Average_b",
    )
    for split in ("test", "val", "train"):
        for row in (value for value in items if value["split"] == split):
            for match in (value for value in kept if value["split"] != split):
                exact = row["image_sha256"] == match["image_sha256"]
                distance = (row["phash"] ^ match["phash"]).bit_count()
                same_reference = all(row[field] == match[field] for field in reference_fields)
                if exact or distance <= 5 or same_reference:
                    removed.append(
                        {
                            "sample": row["ID"],
                            "split": split,
                            "kept_sample": match["ID"],
                            "kept_split": match["split"],
                            "same_content": exact,
                            "phash_distance": distance,
                            "same_reference_vector": same_reference,
                        }
                    )
                    break
            else:
                kept.append(row)
    items[:] = kept
    return removed


def constrain(values):
    values = np.maximum(0, np.rint(values)).astype(int)
    values[:, 1] = np.minimum(values[:, 0], values[:, 1])
    return values


def target(rows):
    return np.asarray([[int(row[name]) for name in LABEL_COLUMNS] for row in rows], dtype=int)


def features(rows):
    return np.stack([row["geometry"].vector() for row in rows])


def fit(train, validation, artifact, manifest_sha256):
    x_train, x_val = features(train), features(validation)
    y_train, y_val = target(train), target(validation)
    scaler = StandardScaler().fit(x_train)
    train_normal = scaler.transform(x_train)
    val_normal = scaler.transform(x_val)
    denominators = np.maximum(1, np.median(y_train, axis=0))

    scores = {}
    models = {}
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha).fit(train_normal, y_train)
        prediction = constrain(model.predict(val_normal))
        scores[alpha] = float(np.mean(np.abs(prediction - y_val) / denominators))
        models[alpha] = model
    best = min(scores, key=scores.get)
    ranges = {}
    for name in ("component_count", "foreground_share"):
        values = x_train[:, FEATURES.index(name)]
        low, high = np.quantile(values, (0.02, 0.98))
        margin = 0.20 * (high - low)
        ranges[name] = [float(max(0, low - margin)), float(high + margin)]
    optimal = models[best]
    version_input = f"{manifest_sha256}:{best}:{optimal.coef_.tobytes().hex()}"
    version = f"africarice-white-ridge-{hashlib.sha256(version_input.encode()).hexdigest()[:10]}"
    record = {
        "schema": SCHEMA,
        "version": version,
        "features": list(FEATURES),
        "targets": list(TARGETS),
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficients": optimal.coef_.tolist(),
        "intercepts": optimal.intercept_.tolist(),
        "tested_ranges": ranges,
        "alpha": best,
        "manifest_sha256": manifest_sha256,
        "source": "UNIDO / AfricaRice Quality Assessment Challenge, CC BY-SA 4.0 data",
        "scope": "Public-data-only research prototype for a visible white-rice sample",
    }
    artifact.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return RiceCalibration.load(artifact), scores


def measure(expected, actual):
    error = actual - expected
    ref_share = 100 * expected[:, 1] / np.maximum(expected[:, 0], 1)
    estimate_share = 100 * actual[:, 1] / np.maximum(actual[:, 0], 1)
    return {
        "n": len(expected),
        "count_mae": float(np.mean(np.abs(error[:, 0]))),
        "count_bias": float(np.mean(error[:, 0])),
        "broken_count_mae": float(np.mean(np.abs(error[:, 1]))),
        "broken_count_bias": float(np.mean(error[:, 1])),
        "broken_share_mae_percentage_points": float(np.mean(np.abs(estimate_share - ref_share))),
        "broken_share_p90_error_percentage_points": float(
            np.percentile(np.abs(estimate_share - ref_share), 90)
        ),
    }


def latency(times):
    return {"p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def serial_inference_ms(path: Path, calibration: RiceCalibration) -> float:
    start = perf_counter()
    with Image.open(path) as image:
        try:
            geometry = analyze_photo(image)
            if calibration.applicable(geometry):
                calibration.estimate(geometry)
        except RicePhotoError:
            pass
    return (perf_counter() - start) * 1000


def capture_checks(root: Path | None, model: RiceCalibration):
    if root is None:
        return None
    results = []
    for path in sorted(root.rglob("*")):
        if (
            not path.is_file()
            or path.name.startswith(".")
            or path.suffix.lower() in {".md", ".txt"}
        ):
            continue
        with Image.open(path) as image:
            try:
                result = analyze_photo(image)
                reason = None if model.applicable(result) else "outside_public_calibration_range"
            except RicePhotoError as exc:
                reason = str(exc)
        results.append({"path": path.relative_to(root).as_posix(), "reason": reason})
    return {
        "n": len(results),
        "accepted": sum(not row["reason"] for row in results),
        "rows": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phone-diagnostic", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        extracted = []
        for row in pool.map(lambda item: extract(args.manifest.parent, item), manifest):
            extracted.append(row)
            if len(extracted) % 20 == 0:
                print(f"Extracted {len(extracted)}/{len(manifest)}", flush=True)
    exclusions = remove_cross_split_duplicates(extracted)
    all_splits = {
        key: [r for r in extracted if r["split"] == key] for key in ("train", "val", "test")
    }
    usable = {
        key: [r for r in rows if r["geometry"] is not None] for key, rows in all_splits.items()
    }
    calibration, val_scores = fit(
        usable["train"], usable["val"], args.output / "rice_calibration.json", digest
    )
    report = {
        "protocol": {
            "manifest_sha256": digest,
            "test_archives": sorted(TEST_ARCHIVES),
            "validation_archives": sorted(VALIDATION_ARCHIVES),
            "source": "UNIDO / AfricaRice Quality Assessment Challenge, White subset of Train.csv",
            "split_unit": "Published ZIP archive group, not confirmed physical lots",
            "selected_on": "Validation mean normalized MAE across two target counts",
            "validation_alpha_scores": val_scores,
            "packages": {
                "numpy": np.__version__,
                "scipy": scipy_version,
                "pillow": pillow_version,
                "scikit_learn": sklearn_version,
            },
            "platform": f"{platform.system()} {platform.machine()}",
        },
        "duplicate_exclusions": exclusions,
        "model_version": calibration.version,
        "splits": {},
    }
    median = np.median(target(usable["train"]), axis=0)
    predictions = []
    for key in ("train", "val", "test"):
        rows = usable[key]
        expected = target(rows)
        median_predictions = constrain(np.broadcast_to(median, expected.shape).copy())
        raw = np.array(
            [
                [r["geometry"].features[n] for n in ("component_count", "short_component_count")]
                for r in rows
            ]
        ).astype(int)
        adjusted = np.asarray([calibration.estimate(r["geometry"]) for r in rows])
        accepted = np.asarray([calibration.applicable(r["geometry"]) for r in rows])
        report["splits"][key] = {
            "input_rows": len(all_splits[key]),
            "capturable_rows": len(rows),
            "capture_reasons": dict(
                Counter(r["reason"] or "geometry_extracted" for r in all_splits[key])
            ),
            "raw_geometry": measure(expected, raw),
            "training_median": measure(expected, median_predictions),
            "calibrated_geometry": measure(expected, adjusted),
            "calibrated_on_accepted": measure(expected[accepted], adjusted[accepted])
            if accepted.any()
            else None,
            "coverage": float(accepted.sum() / len(all_splits[key])),
            "in_domain_reference_fraction_range": [
                float(np.min(expected[:, 1] / expected[:, 0])),
                float(np.max(expected[:, 1] / expected[:, 0])),
            ],
        }
        if key == "test":
            archives = np.asarray([row["archive"].rsplit("/", 1)[-1] for row in rows])
            report["splits"][key]["calibrated_by_archive"] = {
                archive: measure(expected[archives == archive], adjusted[archives == archive])
                for archive in sorted(set(archives))
            }
        for row, reference, naive, simple, predicted, usable_estimate in zip(
            rows, expected, median_predictions, raw, adjusted, accepted, strict=True
        ):
            predictions.append(
                {
                    "id": row["ID"],
                    "split": key,
                    "image_path": row["image_path"],
                    "sha256": row["image_sha256"],
                    "archive": row["archive"],
                    "target_count": reference[0],
                    "target_broken_count": reference[1],
                    "median_count": naive[0],
                    "median_broken_count": naive[1],
                    "raw_count": simple[0],
                    "raw_broken_count": simple[1],
                    "calibrated_count": predicted[0],
                    "calibrated_broken_count": predicted[1],
                    "accepted": bool(usable_estimate),
                }
            )

    # Measure serial file decode, analysis and calibration on every test photo.
    test_elapsed = [
        serial_inference_ms(args.manifest.parent / item["image_path"], calibration)
        for item in all_splits["test"]
    ]
    report["test_serial_cpu_latency"] = latency(test_elapsed)
    report["phone_capture_diagnostic"] = capture_checks(args.phone_diagnostic, calibration)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["splits"]["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
