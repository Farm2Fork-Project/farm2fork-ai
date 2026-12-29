"""Benchmark an opt-in maize identity gate on source-labelled crop images.

Fitting and operating-point selection use different inputs from test. Results
describe the listed cohorts and do not validate a high-volume buyer workflow.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_grading.inference.maize_identity import DINO_SCHEMA, MaizeIdentityGuard, load_dino_encoder
from crop_grading.service.crop_match import LOGIT_SCALE, CropMatchChecker

SEED = 60803
BASELINE_THRESHOLD = 0.50
MAX_CALIBRATION_FALSE_ACCEPT_RATE = 0.05


@dataclass(frozen=True)
class Photo:
    path: Path
    crop: str
    split: str
    source: str
    group: str
    digest: str


def digest(path):
    out = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            out.update(data)
    return out.hexdigest()


def photo(path, crop, split, source, group, expected=""):
    sha256 = digest(path)
    if expected and expected != sha256:
        raise ValueError(f"Image hash mismatch: {path}")
    return Photo(path, crop, split, source, group, sha256)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def paired(manifest, split, cap=None):
    rows = csv_rows(manifest)
    if cap and len(rows) > cap:
        rows = random.Random(SEED).sample(rows, cap)
    return [
        photo(
            manifest.parent / row["image_path"],
            row["crop"],
            split,
            row["source"],
            row["group_id"],
            row["sha256"],
        )
        for row in rows
    ]


def curated():
    by_crop = defaultdict(list)
    for row in csv_rows(ROOT / "data/metadata/dedup_train_labels.csv"):
        by_crop[row["crop_label"]].append(row)
    rng = random.Random(SEED)
    result = []
    for crop, count in (("maize", 72), ("wheat", 40), ("rice", 40), ("mango", 40)):
        for row in rng.sample(by_crop[crop], min(count, len(by_crop[crop]))):
            result.append(
                photo(
                    ROOT / row["image_path"],
                    crop,
                    "train",
                    row["source"],
                    "curated:" + row["source"],
                )
            )
    return result


def collected_photos():
    """Freeze held-out sources and dates before inspecting their model scores."""
    raw = ROOT / "data/raw"
    acquisition = [
        ("maize-detector-fresh/development/manifest.csv", "train", None),
        ("paired-phone-maize/harvard/manifest.csv", "calibration", None),
        ("paired-phone-wheat/graindet-lab-test.csv", "calibration", None),
        ("paired-phone-mango/mangodhds_supplemental_manifest.csv", "calibration", 24),
        ("maize-detector-fresh/manifest-reviewed.csv", "test", None),
        ("paired-phone-maize/utfpr/manifest.csv", "test", None),
        ("maize-detector-fresh/independent-controls/manifest.csv", "test", None),
        ("paired-phone-wheat/wheatvision-phone-test.csv", "test", None),
        ("paired-phone-rice/manifest.csv", "test", None),
        ("paired-phone-mango/fruitvision_manifest.csv", "test", 36),
        ("paired-phone-mango/surface_defects_manifest.csv", "test", 24),
    ]
    records = curated()
    for name, split, limit in acquisition:
        records.extend(paired(raw / name, split, limit))
    paths = sorted((raw / "africarice-white/images").glob("*.png"))
    if not paths:
        raise ValueError("No locally acquired AfricaRice calibration images")
    for path in random.Random(SEED).sample(paths, min(len(paths), 24)):
        records.append(
            photo(path, "rice", "calibration", "AfricaRice white grain images", "africarice:white")
        )
    historical = ROOT.parent / "research/results/field-diagnostic-2026-10-14-01"
    for row in csv_rows(historical / "manifest.csv"):
        records.append(
            photo(
                historical / "images" / row["image_path"],
                row["crop_label"],
                "historical_diagnostic",
                "25 supplied photos, capture provenance unverified",
                "supplied:unknown",
                row["sha256"],
            )
        )
    groups, seen = {}, set()
    for record in records:
        if groups.setdefault(record.group, record.split) != record.split:
            raise ValueError(f"Capture group crosses splits: {record.group}")
        if record.digest in seen:
            raise ValueError(f"Exact duplicate image in benchmark: {record.path}")
        seen.add(record.digest)
    return records


@torch.inference_mode()
def embed(checker, records):
    features = []
    input_seconds = []
    for idx, record in enumerate(records, start=1):
        before = time.perf_counter()
        with Image.open(record.path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        vector = checker.encode_image(image).reshape(-1).to(dtype=torch.float64)
        vector = torch.nn.functional.normalize(vector, dim=0)
        features.append(vector.cpu())
        input_seconds.append(time.perf_counter() - before)
        if idx % 80 == 0:
            print(f"Embedded {idx}/{len(records)} images", flush=True)
    matrix = torch.stack(features)
    logits = LOGIT_SCALE * matrix @ checker.class_embeddings.to(dtype=matrix.dtype).T
    base_probability = logits.softmax(dim=1)[:, checker.class_names.index("maize")].numpy()
    return matrix.numpy(), base_probability, input_seconds


def calibration_threshold(probability, is_maize):
    """Maximize maize retention under a prespecified observed false-accept limit."""
    grid = np.linspace(0.01, 1.0, 100)
    options = []
    for cutoff in grid:
        accept = probability >= cutoff
        wrong = np.count_nonzero(accept & ~is_maize) / np.count_nonzero(~is_maize)
        if wrong <= MAX_CALIBRATION_FALSE_ACCEPT_RATE:
            retained = np.count_nonzero(accept & is_maize)
            options.append((retained, -wrong, float(cutoff)))
    return max(options)[-1]


def by_model(rows, field, cutoff):
    positives = [row for row in rows if row["crop"] == "maize"]
    negatives = [row for row in rows if row["crop"] != "maize"]
    return {
        "maize_photos": len(positives),
        "true_maize_passes": sum(row[field] >= cutoff for row in positives),
        "true_maize_referrals": sum(row[field] < cutoff for row in positives),
        "wrong_crop_photos": len(negatives),
        "wrong_crop_passes": sum(row[field] >= cutoff for row in negatives),
        "wrong_crop_referrals": sum(row[field] < cutoff for row in negatives),
    }


def grouped_summary(rows, thresholds):
    cohorts = defaultdict(list)
    for row in rows:
        split, crop, source, group = (row[key] for key in ("split", "crop", "source", "group"))
        for name in (
            split,
            f"{split}/{crop}",
            f"{split}/{crop}/{source}",
            f"{split}/{crop}/{source}/{group}",
        ):
            cohorts[name].append(row)
    return {
        cohort: {model: by_model(group, model, cutoff) for model, cutoff in thresholds.items()}
        for cohort, group in sorted(cohorts.items())
    }


def run(weights, output):
    output.mkdir(parents=True, exist_ok=False)
    records = collected_photos()
    torch.set_num_threads(1)
    checker = CropMatchChecker.load(weights, BASELINE_THRESHOLD)
    matrix, baseline, durations = embed(checker, records)
    is_maize = np.array([record.crop == "maize" for record in records])
    fit = np.array([record.split == "train" for record in records])
    calibration = np.array([record.split == "calibration" for record in records])
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED)
    clf.fit(matrix[fit], is_maize[fit])
    if clf.classes_.tolist() != [False, True]:
        raise ValueError("Classifier did not learn both maize and wrong-crop examples")
    candidate = clf.predict_proba(matrix)[:, 1]
    threshold = calibration_threshold(candidate[calibration], is_maize[calibration])
    thresholds = {"clip_default": BASELINE_THRESHOLD, "clip_linear": threshold}
    predictions = [
        {
            "image": str(record.path.relative_to(ROOT.parent)),
            "crop": record.crop,
            "split": record.split,
            "source": record.source,
            "group": record.group,
            "sha256": record.digest,
            "clip_default": float(baseline[i]),
            "clip_linear": float(candidate[i]),
        }
        for i, record in enumerate(records)
    ]
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    weights_sha256 = digest(weights)
    artifact = {
        "schema": "farm2fork-maize-clip-linear-v1",
        "weights_sha256": weights_sha256,
        "threshold": threshold,
        "coefficients": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }
    (output / "candidate.json").write_text(json.dumps(artifact, indent=2) + "\n")
    report = {
        "weights_sha256": weights_sha256,
        "seed": SEED,
        "thresholds": thresholds,
        "calibration_max_observed_wrong_crop_accept_fraction": MAX_CALIBRATION_FALSE_ACCEPT_RATE,
        "clip_and_image_load_p50_ms_single_cpu_thread": 1000 * float(np.median(durations)),
        "photo_counts": dict(Counter(record.split for record in records)),
        "cohorts": grouped_summary(predictions, thresholds),
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report["cohorts"][k] for k in ("calibration", "test")}, indent=2))


def mismatch_operating_point(rows):
    calibration = [row for row in rows if row["split"] == "calibration"]
    ranks = []
    for b in range(1, 51):
        for l in range(1, 100):
            clip_cutoff, linear_cutoff = b / 100, l / 100
            maize_referrals = sum(
                row["crop"] == "maize"
                and row["clip_default"] < clip_cutoff
                and row["clip_linear"] < linear_cutoff
                for row in calibration
            )
            wrong_referrals = sum(
                row["crop"] != "maize"
                and row["clip_default"] < clip_cutoff
                and row["clip_linear"] < linear_cutoff
                for row in calibration
            )
            if maize_referrals == 0:
                ranks.append((wrong_referrals, clip_cutoff, linear_cutoff))
    return max(ranks)[1:]


def run_mismatch(output, prior):
    output.mkdir(parents=True, exist_ok=False)
    rows = csv_rows(prior / "predictions.csv")
    for row in rows:
        for column in ("clip_default", "clip_linear"):
            row[column] = float(row[column])
    clip_cutoff, linear_cutoff = mismatch_operating_point(rows)
    for row in rows:
        row["mismatch_guard"] = int(
            row["clip_default"] >= clip_cutoff or row["clip_linear"] >= linear_cutoff
        )
    thresholds = {
        **json.loads((prior / "results.json").read_text())["thresholds"],
        "mismatch_guard": 0.5,
    }
    report = grouped_summary(rows, thresholds)
    (output / "results.json").write_text(
        json.dumps(
            {
                "rule": "Refer when baseline maize score and linear maize score both fall below their cutoffs",
                "clip_cutoff": clip_cutoff,
                "linear_cutoff": linear_cutoff,
                "selection": "Highest wrong-crop referrals at zero maize referrals on calibration",
                "cohorts": report,
            },
            indent=2,
        )
        + "\n"
    )
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    candidate = json.loads((prior / "candidate.json").read_text())
    candidate.update(
        schema="farm2fork-maize-clip-mismatch-v1",
        clip_cutoff=clip_cutoff,
        threshold=linear_cutoff,
    )
    (output / "guard.json").write_text(json.dumps(candidate, indent=2) + "\n")
    print(
        json.dumps(
            {split: report[split]["mismatch_guard"] for split in ("calibration", "test")},
            indent=2,
        )
    )


def run_dino(weights, prior, output):
    output.mkdir(parents=True, exist_ok=False)
    records = collected_photos()
    rows = csv_rows(prior / "predictions.csv")
    if [record.digest for record in records] != [row["sha256"] for row in rows]:
        raise ValueError("Comparison rows differ from frozen benchmark.")
    torch.set_num_threads(1)
    model, transform = load_dino_encoder(weights)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(records), 8):
            images = []
            for record in records[start : start + 8]:
                with Image.open(record.path) as raw:
                    images.append(transform(ImageOps.exif_transpose(raw).convert("RGB")))
            matrix = model(torch.stack(images))
            vectors.extend(torch.nn.functional.normalize(matrix.to(torch.float64), dim=1).cpu())
            if start % 80 == 0:
                print(f"DINO embedded {start + len(images)}/{len(records)}", flush=True)
    vector_matrix = torch.stack(vectors).numpy()
    is_maize = np.array([record.crop == "maize" for record in records])
    fit = np.array([record.split == "train" for record in records])
    calibration = np.array([record.split == "calibration" for record in records])
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED)
    clf.fit(vector_matrix[fit], is_maize[fit])
    probabilities = clf.predict_proba(vector_matrix)[:, 1]
    threshold = calibration_threshold(probabilities[calibration], is_maize[calibration])
    for row, probability in zip(rows, probabilities, strict=True):
        row["clip_default"] = float(row["clip_default"])
        row["clip_linear"] = float(row["clip_linear"])
        row["dino_linear"] = float(probability)
        row["clip_dino_strict"] = int(
            row["clip_default"] >= BASELINE_THRESHOLD or row["dino_linear"] >= threshold
        )
    prior_results = json.loads((prior / "results.json").read_text())
    thresholds = {
        **prior_results["thresholds"],
        "dino_linear": threshold,
        "clip_dino_strict": 0.5,
    }
    dino_weights_sha256 = digest(weights)
    artifact = {
        "schema": DINO_SCHEMA,
        "weights_sha256": prior_results["weights_sha256"],
        "dino_weights_sha256": dino_weights_sha256,
        "threshold": threshold,
        "clip_cutoff": BASELINE_THRESHOLD,
        "coefficients": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }
    (output / "guard.json").write_text(json.dumps(artifact, indent=2) + "\n")
    cohorts = grouped_summary(rows, thresholds)
    (output / "results.json").write_text(
        json.dumps(
            {
                "weights_sha256": prior_results["weights_sha256"],
                "dino_weights_sha256": dino_weights_sha256,
                "thresholds": thresholds,
                "clip_dino_strict_rule": "Refer when zero-shot CLIP and linear DINOv2 both fall below their cutoffs",
                "cohorts": cohorts,
            },
            indent=2,
        )
        + "\n"
    )
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {name: cohorts[name]["clip_dino_strict"] for name in ("calibration", "test")}, indent=2
        )
    )


def verify_guard(args):
    rows = csv_rows(args.verify_manifest)
    prior_hashes = {row["sha256"] for row in csv_rows(args.prior / "predictions.csv")}
    selected = set()
    for row in rows:
        image_path = ROOT.parent / row["image"]
        image_hash = digest(image_path)
        if image_hash != row["sha256"] or image_hash in prior_hashes or image_hash in selected:
            raise ValueError(f"Verification image is duplicated or mismatched: {image_path}")
        selected.add(image_hash)
    torch.set_num_threads(1)
    guard = MaizeIdentityGuard.load(args.clip_weights.absolute(), args.artifact, args.dino_weights)
    for row in rows:
        with Image.open(ROOT.parent / row["image"]) as image:
            start = time.perf_counter()
            passed, diagnostic_score = guard.assess(image)
            row["assessment_ms"] = 1000 * (time.perf_counter() - start)
        row["passed"] = int(passed)
        row["diagnostic_score"] = diagnostic_score
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "artifact_version": guard.version,
        "manifest_sha256": digest(args.verify_manifest),
        "checked_input_rows": len(rows),
        "single_cpu_thread_p50_ms": float(np.median([row["assessment_ms"] for row in rows])),
        "cohorts": grouped_summary(rows, {"passed": 0.5}),
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["cohorts"][rows[0]["split"]], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-weights", type=Path)
    parser.add_argument("--prior", type=Path, help="Frozen CLIP fit and prediction folder.")
    parser.add_argument("--dino-weights", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--verify-manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.verify_manifest:
        if not all((args.clip_weights, args.artifact, args.prior)):
            parser.error("Verification requires --prior, --clip-weights and --artifact.")
        verify_guard(args)
    elif args.clip_weights:
        run(args.clip_weights.absolute(), args.output.resolve())
    elif args.prior and args.dino_weights:
        run_dino(args.dino_weights.absolute(), args.prior.resolve(), args.output.resolve())
    elif args.prior:
        run_mismatch(args.output.resolve(), args.prior.resolve())
    else:
        parser.error("Supply --clip-weights for a new fit or --prior for additional comparisons.")


if __name__ == "__main__":
    main()
