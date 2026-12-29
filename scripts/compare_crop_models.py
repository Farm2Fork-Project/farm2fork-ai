"""Compare the current grader and frozen DINOv2/B0 linear probes.

Run from the AI repository with the ML extras installed. The public training split is
the only fit input. Optionally supply a versioned field manifest with grouped splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from crop_grading.constants import GRADE_CLASSES, SUPPORTED_GRADE_CROPS
from crop_grading.data.transforms import build_eval_transforms
from crop_grading.models.multitask_model import CropGradingModel
from crop_grading.service.crop_match import CropMatchChecker
from crop_grading.utils.config import load_config
from scripts.evaluate_field import discover, metrics, sha256, write_csv

CONFIG = ROOT / "configs/grade_only_four_crops_dedup_15ep.yaml"
DINO = "vit_small_patch14_dinov2.lvd142m"
CROPS = SUPPORTED_GRADE_CROPS
KNOWN_GRADES = set(GRADE_CLASSES)
PROBE_CONFIDENCE = 0.7
CROP_THRESHOLD = 0.5


@dataclass(frozen=True)
class Sample:
    path: Path
    crop: str
    grade: str | None
    digest: str


def read_manifest(manifest: Path, root: Path, *, grade: bool = True) -> list[Sample]:
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        return [read_sample(root, row, grade=grade) for row in csv.DictReader(handle)]


def read_sample(root: Path, row: dict, *, grade: bool = True) -> Sample:
    path = (root / row["image_path"]).resolve(strict=True)
    crop = row["crop_label"].strip().lower()
    label = row["grade_label"].strip().upper() if grade else None
    if crop not in CROPS or (grade and label not in KNOWN_GRADES):
        raise ValueError(f"Unsupported crop or grade for {path}: {crop}, {label}")
    return Sample(path, crop, label, sha256(path))


def field_splits(manifest: Path) -> dict[str, list[Sample]]:
    """Read preassigned field splits and reject physical-lot/session overlap."""
    seen_group: dict[tuple[str, str], str] = {}
    splits: dict[str, list[Sample]] = {"field_train": [], "field_val": [], "field_test": []}
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = row["split"].strip().lower()
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Unknown field split: {split}")
            for key in ("lot_id", "session_id", "rubric_version"):
                value = (row.get(key) or "").strip().casefold()
                if value in {"", "unknown", "n/a", "na", "none"}:
                    raise ValueError(f"Field row {reader.line_num} needs a known {key}")
                if key != "rubric_version" and seen_group.setdefault((key, value), split) != split:
                    raise ValueError(f"{key} {value} spans multiple field splits")
            splits[f"field_{split}"].append(read_sample(manifest.parent, row))
    if not all(splits.values()):
        raise ValueError("Field manifest requires nonempty train, val and test splits")
    return splits


def check_exact_overlap(splits: dict[str, list[Sample]]) -> None:
    seen: dict[str, str] = {}
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"{name} contains no images")
        for row in rows:
            previous = seen.setdefault(row.digest, name)
            if previous != name:
                raise ValueError(f"Exact image overlaps {previous} and {name}: {row.path}")


def normalize(features: np.ndarray) -> np.ndarray:
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


@torch.inference_mode()
def extract(encoder, transform, rows: list[Sample], batch_size: int, device) -> np.ndarray:
    vectors = []
    for start in range(0, len(rows), batch_size):
        tensors = []
        for row in rows[start : start + batch_size]:
            with Image.open(row.path) as image:
                tensors.append(transform(image.convert("RGB")))
        vectors.append(encoder(torch.stack(tensors).to(device)).cpu().numpy())
    return np.concatenate(vectors)


def load_b0(checkpoint: Path):
    config = load_config(CONFIG)
    model = CropGradingModel(
        backbone_name=config.model.backbone,
        num_crops=config.model.num_crops,
        num_grades=config.model.num_grades,
        dropout_rate=config.model.dropout_rate,
        pretrained=False,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state))
    return model.eval(), build_eval_transforms(config.data.image_size)


def load_dino(weights: Path):
    # Use timm's native interpolation from the checkpoint's 518px positional
    # embedding grid. The smaller 224px input controls inference cost.
    model = timm.create_model(DINO, pretrained=False, num_classes=0, dynamic_img_size=True)
    model.load_state_dict(load_file(weights), strict=True)
    data_config = timm.data.resolve_model_data_config(model)
    data_config["input_size"] = (3, 224, 224)
    return model.eval(), timm.data.create_transform(**data_config, is_training=False)


def fit_classifier(features: np.ndarray, labels: list[str]) -> LogisticRegression:
    if len(set(labels)) < 2:
        raise ValueError("Probe needs two or more training labels")
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(features, labels)


def fit_grade_heads(train_rows: list[Sample], train: np.ndarray) -> dict[str, LogisticRegression]:
    train_crops = np.asarray([r.crop for r in train_rows])
    train_grades = np.asarray([r.grade for r in train_rows])
    heads = {}
    for crop in sorted(set(train_crops)):
        mask = train_crops == crop
        heads[crop] = fit_classifier(train[mask], train_grades[mask].tolist())
    return heads


def grade_predictions(
    heads: dict[str, LogisticRegression], rows: list[Sample], features: np.ndarray
) -> np.ndarray:
    """Apply the head for the selected crop. Absent training grades receive zero mass."""
    test_crops = np.asarray([r.crop for r in rows])
    result = np.zeros((len(rows), len(GRADE_CLASSES)))
    for crop in set(test_crops):
        clf = heads[crop]
        indices = [GRADE_CLASSES.index(grade) for grade in clf.classes_]
        result[np.ix_(test_crops == crop, indices)] = clf.predict_proba(
            features[test_crops == crop]
        )
    return result


def summarize_grade(rows, probabilities, split, model_name, predictions):
    grades = []
    for row, scores in zip(rows, probabilities, strict=True):
        index = int(scores.argmax())
        grades.append(
            {
                "split": split,
                "model": model_name,
                "image_path": str(row.path),
                "sha256": row.digest,
                "crop": row.crop,
                "true_grade": row.grade,
                "predicted_grade": GRADE_CLASSES[index],
                "confidence": float(scores[index]),
                "correct": row.grade == GRADE_CLASSES[index],
                **{grade: float(score) for grade, score in zip(GRADE_CLASSES, scores, strict=True)},
            }
        )
    predictions.extend(grades)
    return {
        "overall": metrics(grades, PROBE_CONFIDENCE),
        "by_crop": {
            crop: metrics([r for r in grades if r["crop"] == crop], PROBE_CONFIDENCE)
            for crop in sorted({row.crop for row in rows})
        },
    }


def summarize_crop(rows, probabilities, classes, split, model_name, predictions):
    by_crop = defaultdict(
        lambda: {
            "n": 0,
            "top1_correct": 0,
            "correct_selection_accepted": 0,
            "wrong_selections_accepted": 0,
        }
    )
    for row, scores in zip(rows, probabilities, strict=True):
        top = classes[int(scores.argmax())]
        score = float(scores[classes.index(row.crop)]) if row.crop in classes else None
        wrong = sum(
            scores[classes.index(crop)] >= CROP_THRESHOLD for crop in CROPS if crop != row.crop
        )
        counts = by_crop[row.crop]
        counts["n"] += 1
        counts["top1_correct"] += int(top == row.crop or (row.crop == "other" and top not in CROPS))
        counts["correct_selection_accepted"] += int(score is not None and score >= CROP_THRESHOLD)
        counts["wrong_selections_accepted"] += int(wrong)
        predictions.append(
            {
                "split": split,
                "model": model_name,
                "image_path": str(row.path),
                "sha256": row.digest,
                "true_crop": row.crop,
                "top": top,
                "true_crop_score": score,
                **{crop: float(scores[classes.index(crop)]) for crop in CROPS},
            }
        )
    totals = {
        key: sum(counts[key] for counts in by_crop.values()) for key in next(iter(by_crop.values()))
    }
    return {
        "overall": totals,
        "by_crop": dict(by_crop),
        "wrong_trials": sum(len(CROPS) - int(row.crop in CROPS) for row in rows),
    }


@torch.inference_mode()
def measure(encoder: nn.Module, transform, row: Sample) -> dict:
    """Local batch-of-one preprocessing + encoder timings, independent of dataset I/O."""
    with Image.open(row.path) as source:
        image = source.convert("RGB")
    durations = []
    for index in range(23):
        start = perf_counter()
        encoder(transform(image).unsqueeze(0))
        if index >= 3:
            durations.append((perf_counter() - start) * 1000)
    return {
        "p50_ms": round(float(np.median(durations)), 2),
        "p95_ms": round(float(np.percentile(durations, 95)), 2),
        "parameter_count": sum(parameter.numel() for parameter in encoder.parameters()),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in encoder.parameters()),
        "image_sha256": row.digest,
        "timed_runs": len(durations),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dinov2-weights", type=Path)
    parser.add_argument("--clip-weights", type=Path)
    parser.add_argument("--diagnostic-dir", type=Path, default=ROOT / "data/field_test")
    parser.add_argument("--field-manifest", type=Path)
    parser.add_argument("--cross-source-manifest", type=Path)
    parser.add_argument(
        "--external-grade-manifest",
        type=Path,
        help="Test-only cross-source RGB grades, with any rubric mapping defined by the caller",
    )
    parser.add_argument(
        "--negative-dir", type=Path, action="append", help="Known out-of-scope test images"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--feature-device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch size must be positive")
    torch.set_num_threads(args.threads)
    config = load_config(CONFIG)
    manifests = {
        split: ROOT / getattr(config.data, f"{split}_manifest")
        for split in ("train", "val", "test")
    }
    splits = {split: read_manifest(path, ROOT) for split, path in manifests.items()}
    diagnostic, excluded = discover(args.diagnostic_dir)
    if excluded:
        raise ValueError(f"Invalid diagnostic photos: {excluded}")
    splits["diagnostic"] = [read_sample(args.diagnostic_dir, row) for row in diagnostic]
    if args.field_manifest:
        splits.update(field_splits(args.field_manifest))
        manifests["field"] = args.field_manifest
    if args.cross_source_manifest:
        manifests["cross_source"] = args.cross_source_manifest
        splits["cross_source"] = read_manifest(args.cross_source_manifest, ROOT, grade=False)
    if args.external_grade_manifest:
        manifests["external_grade"] = args.external_grade_manifest
        splits["external_grade"] = read_manifest(
            args.external_grade_manifest, args.external_grade_manifest.parent
        )
    if args.negative_dir:
        splits["out_of_scope"] = [
            Sample(path.resolve(), "other", None, sha256(path))
            for directory in args.negative_dir
            for path in sorted(directory.rglob("*"))
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
    check_exact_overlap(splits)
    args.output.mkdir(parents=True, exist_ok=False)

    report = {
        "protocol": {
            "grade_threshold_descriptive_only": PROBE_CONFIDENCE,
            "crop_threshold_descriptive_only": CROP_THRESHOLD,
            "fit": "Balanced logistic regression, C=1; per-crop grade heads; L2-normalized embeddings",
            "baseline": "Frozen seed-42 EfficientNet-B0 grade head; supplied crop for per-crop candidates",
            "field": "Optional field-adapted heads fit on public train + field_train; test untouched by fit",
            "other_inputs": "Variety and optional out-of-scope images contribute crop ID only.",
            "external_grade": "Caller-supplied test grades can use a different rubric; no fit input.",
            "platform": f"{platform.system()} {platform.machine()}",
            "feature_device": args.feature_device,
            "latency_device": "cpu",
            "versions": {
                "torch": torch.__version__,
                "timm": timm.__version__,
                "sklearn": sklearn_version,
            },
            "threads": args.threads,
            "batch_size": args.batch_size,
            "splits": {key: len(value) for key, value in splits.items()},
            "manifest_sha256": {key: sha256(path) for key, path in manifests.items()},
            "weights_sha256": {
                key: sha256(path)
                for key, path in {
                    "baseline": args.checkpoint,
                    "dinov2": args.dinov2_weights,
                    "clip": args.clip_weights,
                }.items()
                if path is not None
            },
        },
        "grade": {},
        "crop": {},
        "latency": {},
    }
    grade_rows, crop_rows = [], []
    b0, transform = load_b0(args.checkpoint)
    encoders = [("b0_probe", b0.backbone, transform)]
    if args.dinov2_weights:
        encoders.append(("dinov2_probe", *load_dino(args.dinov2_weights)))
    fit_sets = [("public", ("train",))]
    if "field_train" in splits:
        fit_sets.append(("adapted", ("train", "field_train")))
    eval_sets = [split for split in splits if split not in {"train", "field_train"}]

    for name, encoder, preprocess in encoders:
        print(f"{name}: measuring CPU latency", flush=True)
        report["latency"][name] = measure(encoder, preprocess, splits["diagnostic"][0])
        encoder.to(args.feature_device)
        features = {}
        for split, rows in splits.items():
            print(f"{name}: extracting {split} ({len(rows)})", flush=True)
            features[split] = extract(
                encoder, preprocess, rows, args.batch_size, args.feature_device
            )
        if name == "b0_probe":
            with torch.inference_mode():
                for split in eval_sets:
                    if splits[split][0].grade is None:
                        continue
                    base_probs = b0.grade_head(torch.from_numpy(features[split])).softmax(1).numpy()
                    report["grade"].setdefault("b0_frozen", {})[split] = summarize_grade(
                        splits[split], base_probs, split, "b0_frozen", grade_rows
                    )
        features = {split: normalize(values) for split, values in features.items()}
        for suffix, fit_splits in fit_sets:
            probe_name = f"{name}_{suffix}"
            fit_rows = [row for split in fit_splits for row in splits[split]]
            fit_features = np.concatenate([features[split] for split in fit_splits])
            crop_head = fit_classifier(fit_features, [r.crop for r in fit_rows])
            grade_heads = fit_grade_heads(fit_rows, fit_features)
            for split in eval_sets:
                crop_probs = crop_head.predict_proba(features[split])
                report["crop"].setdefault(probe_name, {})[split] = summarize_crop(
                    splits[split],
                    crop_probs,
                    list(crop_head.classes_),
                    split,
                    probe_name,
                    crop_rows,
                )
                if splits[split][0].grade is None:
                    continue
                probs = grade_predictions(grade_heads, splits[split], features[split])
                report["grade"].setdefault(probe_name, {})[split] = summarize_grade(
                    splits[split], probs, split, probe_name, grade_rows
                )

    if args.clip_weights:
        from crop_grading.service.crop_match import LOGIT_SCALE

        checker = CropMatchChecker.load(args.clip_weights, CROP_THRESHOLD)
        with torch.inference_mode():
            for split in eval_sets:
                print(f"clip_current: scoring {split} ({len(splits[split])})", flush=True)
                scores = []
                for row in splits[split]:
                    with Image.open(row.path) as image:
                        embedding = torch.nn.functional.normalize(
                            checker.encode_image(image), dim=-1
                        )
                    scores.append(
                        (LOGIT_SCALE * embedding @ checker.class_embeddings.T)
                        .softmax(-1)
                        .reshape(-1)
                        .numpy()
                    )
                report["crop"].setdefault("clip_current", {})[split] = summarize_crop(
                    splits[split],
                    np.stack(scores),
                    checker.class_names,
                    split,
                    "clip_current",
                    crop_rows,
                )

    write_csv(args.output / "grade_predictions.csv", grade_rows)
    write_csv(args.output / "crop_predictions.csv", crop_rows)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
