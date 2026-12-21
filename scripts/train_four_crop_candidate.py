"""Train portable crop-specific grading heads and evaluate a four-crop release candidate."""

from __future__ import annotations

import argparse
import json
import platform
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from compare_crop_models import (
    CONFIG,
    ROOT,
    Sample,
    check_exact_overlap,
    load_b0,
    load_dino,
    normalize,
    read_manifest,
    summarize_grade,
)
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from crop_grading.constants import GRADE_CLASSES, SUPPORTED_GRADE_CROPS
from crop_grading.inference.four_crop_candidate import CropHead, load_heads, save_heads
from crop_grading.utils.config import load_config
from scripts.evaluate_field import sha256, write_csv

CROPS = SUPPORTED_GRADE_CROPS
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}")


def capture_key(row: Sample):
    stamp = TIMESTAMP.search(row.path.stem) if row.crop in {"wheat", "maize"} else None
    return (row.crop, stamp[0]) if stamp else None


def remove_shared_captures(splits):
    blocked = set()
    removed = {}
    for split in ("test", "val", "train"):
        rows = splits[split]
        keys = {capture_key(row) for row in rows} - {None}
        splits[split] = [row for row in rows if capture_key(row) not in blocked]
        removed[split] = len(rows) - len(splits[split])
        blocked.update(keys)
    return removed


def whole_image(image: Image.Image) -> Image.Image:
    border = np.asarray(image.resize((8, 8), Image.Resampling.BOX))
    edges = np.concatenate((border[0], border[-1], border[1:-1, 0], border[1:-1, -1]))
    color = tuple(int(value) for value in np.median(edges, axis=0))
    return ImageOps.pad(image, (256, 256), method=Image.Resampling.BICUBIC, color=color)


@torch.inference_mode()
def embed(encoder, preprocess, rows, device, batch_size):
    centers, wholes = [], []
    for index in range(0, len(rows), batch_size):
        pairs = []
        for row in rows[index : index + batch_size]:
            with Image.open(row.path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            pairs.append(torch.stack((preprocess(image), preprocess(whole_image(image)))))
        output = encoder(torch.cat(pairs).to(device)).cpu().numpy()
        centers.append(output[::2])
        wholes.append(output[1::2])
    center = normalize(np.concatenate(centers))
    whole = normalize(np.concatenate(wholes))
    return center, np.concatenate((center, whole), axis=1)


def model_features(embeddings):
    return {
        "b0_center": embeddings["b0"][0],
        "b0_views": embeddings["b0"][1],
        "dino_center": embeddings["dino"][0],
        "dino_views": embeddings["dino"][1],
        "combined_views": np.concatenate((embeddings["b0"][1], embeddings["dino"][1]), axis=1),
    }


def fit_crop(crop, splits, features):
    train_mask = np.array([row.crop == crop for row in splits["train"]])
    val_mask = np.array([row.crop == crop for row in splits["val"]])
    train_labels = [row.grade for row in splits["train"] if row.crop == crop]
    val_labels = [row.grade for row in splits["val"] if row.crop == crop]
    candidates = []
    for family, train in features["train"].items():
        val = features["val"][family][val_mask]
        for regularization in (0.1, 1.0, 10.0):
            for balance in (None, "balanced"):
                clf = LogisticRegression(C=regularization, class_weight=balance, max_iter=600).fit(
                    train[train_mask], train_labels
                )
                prediction = clf.predict(val)
                score = float(
                    f1_score(
                        val_labels,
                        prediction,
                        labels=sorted(set(val_labels)),
                        average="macro",
                        zero_division=0,
                    )
                )
                candidates.append((score, family, regularization, balance, clf))
    # Validation macro-F1 is primary. Break ties by preferring one encoder and
    # then the smaller single-view feature vector.
    best = max(
        candidates,
        key=lambda row: (row[0], row[1] != "combined_views", row[1].endswith("_center"), -row[2]),
    )
    score, family, regularization, balance, clf = best
    head = CropHead(
        family, tuple(clf.classes_), tuple(map(tuple, clf.coef_)), tuple(clf.intercept_)
    )
    return head, {
        "validation_macro_f1": score,
        "family": family,
        "regularization": regularization,
        "class_weight": balance,
        "train_counts": dict(Counter(train_labels)),
        "validation_counts": dict(Counter(val_labels)),
    }


def score_heads(rows, features, heads):
    result = np.zeros((len(rows), len(GRADE_CLASSES)))
    for crop in {row.crop for row in rows}:
        head = heads[crop]
        mask = np.asarray([row.crop == crop for row in rows])
        result[mask] = head.probabilities(features[head.feature_family][mask])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--diagnostic-manifest", type=Path, required=True)
    parser.add_argument("--external-mango", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    config = load_config(CONFIG)
    manifests = {
        name: ROOT / getattr(config.data, f"{name}_manifest") for name in ("train", "val", "test")
    }
    splits = {name: read_manifest(manifest, ROOT) for name, manifest in manifests.items()}
    splits["diagnostic"] = read_manifest(
        args.diagnostic_manifest, args.diagnostic_manifest.parent / "images"
    )
    manifests["diagnostic"] = args.diagnostic_manifest
    if args.external_mango:
        splits["external_mango"] = read_manifest(args.external_mango, args.external_mango.parent)
        manifests["external_mango"] = args.external_mango
    check_exact_overlap(splits)
    captures_removed = remove_shared_captures(splits)
    b0, b0_transform = load_b0(args.b0)
    dino, dino_transform = load_dino(args.dino)
    encoders = {"b0": (b0.backbone, b0_transform), "dino": (dino, dino_transform)}
    all_embeddings = {split: {} for split in splits}
    for name, (encoder, transform) in encoders.items():
        encoder.to(args.device)
        for split, rows in splits.items():
            start = perf_counter()
            print(f"{name}: {split}, {len(rows)} images", flush=True)
            all_embeddings[split][name] = embed(
                encoder, transform, rows, args.device, args.batch_size
            )
            print(f"  {perf_counter() - start:.1f}s", flush=True)
        encoder.to("cpu")
    features = {split: model_features(embeddings) for split, embeddings in all_embeddings.items()}

    heads, selection = {}, {}
    for crop in CROPS:
        heads[crop], selection[crop] = fit_crop(crop, splits, features)
    head_path = args.output / "crop_heads.json"
    save_heads(head_path, heads)
    heads = load_heads(head_path)

    predictions, report = [], {}
    for split, rows in splits.items():
        if split == "train":
            continue
        scores = score_heads(rows, features[split], heads)
        report.setdefault("candidate", {})[split] = summarize_grade(
            rows, scores, split, "candidate", predictions
        )

    # Reproduce the original checkpoint on the exact saved image lists.
    # Its center transform ran through the same crop selection-independent path.
    b0.to(args.device)
    with torch.inference_mode():
        for split, rows in splits.items():
            if split == "train":
                continue
            logits = []
            for start in range(0, len(rows), args.batch_size):
                tensors = []
                for row in rows[start : start + args.batch_size]:
                    with Image.open(row.path) as image:
                        tensors.append(b0_transform(image.convert("RGB")))
                tensors = torch.stack(tensors).to(args.device)
                logits.append(b0.grade_head(b0.backbone(tensors)).softmax(1).cpu().numpy())
            report.setdefault("frozen_baseline", {})[split] = summarize_grade(
                rows, np.concatenate(logits), split, "frozen_baseline", predictions
            )
    result = {
        "scope": "Research release candidate grading all four supported crops under public dataset rubrics",
        "platform": f"{platform.system()} {platform.machine()}",
        "feature_device": args.device,
        "weights_sha256": {
            "efficientnet_b0": sha256(args.b0),
            "dinov2_small": sha256(args.dino),
            "crop_heads": sha256(head_path),
        },
        "manifests_sha256": {name: sha256(path) for name, path in manifests.items()},
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "removed_capture_proxy": captures_removed,
        "heads": selection,
        "grades_missing_from_training": {
            crop: sorted(set(GRADE_CLASSES) - set(head.grades)) for crop, head in heads.items()
        },
        "models": report,
    }
    write_csv(args.output / "predictions.csv", predictions)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "heads": selection,
                "test": {model: metrics["test"]["overall"] for model, metrics in report.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
