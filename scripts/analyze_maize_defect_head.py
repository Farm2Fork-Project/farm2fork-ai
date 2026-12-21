"""Test whether known kernel crops support defect recognition across phone capture dates."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from compare_crop_models import load_b0, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from train_maize_detector import phone_records

from crop_grading.inference.maize_detector import (
    MaizeDetector,
    TextureHead,
    crop_kernel,
    texture_features,
)


def crop_rows(records):
    for name, _, frame, _, _, boxes in records:
        for box, label in boxes:
            yield name, crop_kernel(frame, box), label


def package_texture(detector_path, artifact_path, head: TextureHead, validation):
    detector = MaizeDetector.load(detector_path)
    detector.texture_head = head
    errors = []
    for _, _, frame, total, defective, _ in validation:
        kernels = [item for item in detector.detect(frame) if item.category != 2]
        if len(kernels) >= 4:
            estimate = statistics.mean(item.defect_probability for item in kernels)
            errors.append(abs(estimate - defective / total))
    bundle = torch.load(detector_path, map_location="cpu", weights_only=True)
    bundle["texture_head"] = {
        "offset": torch.from_numpy(head.offset),
        "scale": torch.from_numpy(head.scale),
        "coefficients": torch.from_numpy(head.coefficients),
        "intercept": head.intercept,
    }
    bundle["version"] = "maize-centers-phone-texture-v3"
    bundle["margin"] = float(max(errors, default=1.0))
    with artifact_path.open("xb") as handle:
        torch.save(bundle, handle)
    MaizeDetector.load(artifact_path)
    return {"val_photos_with_estimate": len(errors), "calibration_margin": bundle["margin"]}


@torch.inference_mode()
def b0_features(rows, checkpoint):
    model, transform = load_b0(checkpoint)
    entries = []
    for i in range(0, len(rows), 24):
        batch = torch.stack([transform(crop) for _, crop, _ in rows[i : i + 24]])
        entries.append(model.backbone(batch).cpu().numpy())
    return normalize(np.concatenate(entries))


def metrics(prediction, rows):
    truth = np.asarray([label for _, _, label in rows])
    names = np.asarray([name for name, _, _ in rows])
    item_errors = [
        abs(prediction[names == name].mean() - truth[names == name].mean()) for name in set(names)
    ]
    return {
        "kernels": len(rows),
        "defective": int(truth.sum()),
        "photos": len(set(names)),
        "auc_roc": float(roc_auc_score(truth, prediction)),
        "correct_at_half": int(np.sum((prediction >= 0.5) == truth)),
        "aggregate_share_mae_pp": 100 * float(np.mean(item_errors)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-development", type=Path, required=True)
    parser.add_argument("--b0", type=Path)
    parser.add_argument("--singletons", type=Path)
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--packaged", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.detector) != bool(args.packaged):
        parser.error("Both --detector and --packaged are required to export a texture head")
    train = list(crop_rows(phone_records(args.phone_development, groups={"harvard-20250210"})))
    validation = list(phone_records(args.phone_development, groups={"harvard-20250225"}))
    val = list(crop_rows(validation))
    if args.singletons:
        train.extend(crop_rows(phone_records(args.singletons, split="train")))
    combined = train + val
    y = np.asarray([label for _, _, label in train])
    feature_sets = {
        "color_texture": np.stack([texture_features(crop) for _, crop, _ in combined]),
    }
    if args.b0:
        feature_sets["frozen_b0"] = b0_features(combined, args.b0)
    result = {}
    policy = None
    for name, matrix in feature_sets.items():
        train_features, val_features = matrix[: len(train)], matrix[len(train) :]
        if name == "color_texture":
            scale = StandardScaler().fit(train_features)
            train_features, val_features = (
                scale.transform(train_features),
                scale.transform(val_features),
            )
        clf = LogisticRegression(C=1, class_weight="balanced", max_iter=500).fit(train_features, y)
        result[name] = metrics(clf.predict_proba(val_features)[:, 1], val)
        if name == "color_texture" and args.packaged:
            head = TextureHead(scale.mean_, scale.scale_, clf.coef_[0], float(clf.intercept_[0]))
            policy = package_texture(args.detector, args.packaged, head, validation)
    report = {
        "scope": "Development diagnostic on publisher boxes. Localization bypassed only here.",
        "training_group": "harvard-20250210",
        "validation_group": "harvard-20250225",
        "training_kernels": len(train),
        "metrics": result,
        "singletons_manifest": str(args.singletons) if args.singletons else None,
        "packaged_policy": policy,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
