"""Fit a separate defect classifier and preserve the frozen maize box detector."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from train_maize_detector import detection_matches, espol, phone_records

from crop_grading.inference.maize_detector import (
    MIN_GRAINS,
    MaizeDetector,
    TextureHead,
    crop_kernel,
    texture_features,
)
from crop_grading.inference.maize_patch_head import DefectNet, PatchDefectHead, patch_tensor

FIT_GROUP = {"harvard-20250210"}
DEV_GROUP = {"harvard-20250225"}


def from_phone(records):
    return [
        (patch_tensor(crop_kernel(frame, box)), category)
        for _, _, frame, _, _, entries in records
        for box, category in entries
    ]


def from_espol(manifest, rng):
    train = espol(manifest)["train"]
    rows = []
    for label in (0, 1):
        crops = [
            (frame, box) for _, frame, entries in train for box, cls, *_ in entries if cls == label
        ]
        rows.extend(
            (patch_tensor(crop_kernel(frame, box)), label)
            for frame, box in rng.sample(crops, min(520, len(crops)))
        )
    return rows


def from_zhang(root, rng):
    rows = []
    for directory in ("good", "crush", "mul"):
        images = sorted((root / directory).glob("*.jpg"))
        if not images:
            raise ValueError(f"Missing Zhang crop folder: {root / directory}")
        count = 720 if directory == "good" else 360
        for path in rng.sample(images, min(len(images), count)):
            with Image.open(path) as image:
                rows.append((patch_tensor(image), int(directory != "good")))
    return rows


def tensors(rows):
    if not rows:
        raise ValueError("No images in maize patch split")
    return torch.stack([patch for patch, _ in rows]), torch.tensor(
        [category for _, category in rows], dtype=torch.float32
    )


def randomize(patches):
    patches = patches.float() / 255
    batch = len(patches)
    if torch.rand(()) < 0.5:
        patches = patches.transpose(-1, -2)
    if torch.rand(()) < 0.5:
        patches = patches.flip(-1)
    if torch.rand(()) < 0.5:
        patches = patches.flip(-2)
    scale = 0.80 + torch.rand(batch, 1, 1, 1) * 0.40
    cast = torch.randn(batch, 3, 1, 1) * 0.035
    return (patches * scale + cast).clamp(0, 1)


def fit_epoch(network, optimizer, data):
    images, labels = data
    network.train()
    weight = torch.where(labels == 1, 0.5 / labels.mean(), 0.5 / (1 - labels.mean()))
    losses = []
    for indices in torch.randperm(len(labels)).split(48):
        logits = network(randomize(images[indices]))
        loss = F.binary_cross_entropy_with_logits(logits, labels[indices], weight[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return statistics.mean(losses)


@torch.inference_mode()
def logits(network, images):
    network.eval()
    return torch.cat([network(batch.float() / 255) for batch in images.split(48)]).cpu().numpy()


def calibration_margin(detector, rows):
    errors = []
    for _, _, frame, total, defective, _ in rows:
        kernels = [item for item in detector.detect(frame) if item.category != 2]
        if len(kernels) >= MIN_GRAINS:
            estimate = detector.defect_share(kernels)
            errors.append(abs(estimate - defective / total))
    return float(max(errors, default=1.0)), len(errors)


def fit_texture(train, development):
    def feature_rows(records):
        samples = [
            (texture_features(crop_kernel(frame, box)), category)
            for _, _, frame, _, _, entries in records
            for box, category in entries
        ]
        features, labels = zip(*samples, strict=True)
        return np.asarray(features), np.asarray(labels)

    train_x, train_y = feature_rows(train)
    dev_x, dev_y = feature_rows(development)
    scaler = StandardScaler().fit(train_x)
    learn = LogisticRegression(C=1, class_weight="balanced", max_iter=500).fit(
        scaler.transform(train_x), train_y
    )
    raw = learn.decision_function(scaler.transform(dev_x))
    platt = LogisticRegression(C=1.0).fit(raw.reshape(-1, 1), dev_y)
    slope, intercept = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    if slope <= 0:
        return None, float(roc_auc_score(dev_y, raw))
    head = TextureHead(
        scaler.mean_,
        scaler.scale_,
        learn.coef_[0] * slope,
        float(learn.intercept_[0] * slope + intercept),
    )
    return head, float(roc_auc_score(dev_y, raw))


def development_error(detector, rows):
    errors = []
    for _, _, frame, total, defective, _ in rows:
        kernels = [item for item in detector.detect(frame) if item.category != 2]
        if kernels:
            estimate = detector.defect_share(kernels)
            errors.append(abs(estimate - defective / total))
    return statistics.mean(errors) if errors else 1.0


def compare_share_adjustment(detector, development):
    class_scores = ([], [])
    photos = []
    for _, _, frame, total, defective, boxes in development:
        kernels = [item for item in detector.detect(frame) if item.category != 2]
        if not kernels:
            continue
        photos.append((detector.defect_share(kernels), defective / total))
        for i, j in detection_matches(kernels, boxes):
            class_scores[boxes[j][1]].append(kernels[i].defect_probability)
    if not all(class_scores):
        return {"selected": "raw_mean", "matched_dev_kernels": list(map(len, class_scores))}
    healthy, damaged = map(statistics.mean, class_scores)
    raw_error = statistics.mean(abs(raw - truth) for raw, truth in photos)
    if healthy >= damaged:
        return {"selected": "raw_mean", "expected_scores": [healthy, damaged]}
    scale = 1 / (damaged - healthy)
    offset = -healthy * scale
    adjusted_error = statistics.mean(
        abs(min(1, max(0, raw * scale + offset)) - truth) for raw, truth in photos
    )
    if adjusted_error < raw_error:
        detector.share_scale, detector.share_offset = scale, offset
    return {
        "selected": "adjusted_mean" if adjusted_error < raw_error else "raw_mean",
        "expected_scores": [healthy, damaged],
        "matched_dev_kernels": list(map(len, class_scores)),
        "raw_dev_share_error_pp": 100 * raw_error,
        "adjusted_dev_share_error_pp": 100 * adjusted_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-phone", type=Path, required=True)
    parser.add_argument("--singletons", type=Path, required=True)
    parser.add_argument("--new-train", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--espol", type=Path, required=True)
    parser.add_argument("--zhang", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if bool(args.new_train) != bool(args.calibration):
        parser.error("Use both new dated training and separate grade calibration sets")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(61904)
    torch.set_num_threads(args.threads)
    rng = random.Random(61904)
    controlled = from_espol(args.espol, rng) + from_zhang(args.zhang, rng)
    train_records = list(phone_records(args.old_phone, groups=FIT_GROUP))
    development_records = list(phone_records(args.old_phone, groups=DEV_GROUP))
    extra = list(phone_records(args.singletons, split="train"))
    grade_calibration = development_records
    if args.new_train:
        extra.extend(phone_records(args.new_train, split="train"))
        grade_calibration = list(phone_records(args.calibration, split="calibration"))
        if not grade_calibration or {r[1] for r in grade_calibration} & {
            r[1] for r in (*extra, *train_records, *development_records)
        }:
            raise ValueError("Need annotated, date-separated grade calibration photos")
    phone = from_phone(train_records + extra)
    phone_data = tensors(phone * 3 + rng.sample(controlled, 480))
    dev_x, dev_y = tensors(from_phone(development_records))
    source_data = tensors(controlled)
    network = DefectNet()
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002)
    history = []
    for epoch in range(6):
        error = fit_epoch(network, optimizer, source_data)
        history.append({"stage": "controlled_pretrain", "epoch": epoch + 1, "loss": error})
        print(json.dumps(history[-1]), flush=True)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.0009)
    best_auc = -1.0
    for epoch in range(12):
        error = fit_epoch(network, optimizer, phone_data)
        values = logits(network, dev_x)
        auc = float(roc_auc_score(dev_y, values))
        history.append(
            {
                "stage": "phone_adaptation",
                "epoch": epoch + 1,
                "loss": error,
                "box_oracle_dev_auc": auc,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch + 1
            best = {k: v.detach().clone() for k, v in network.state_dict().items()}
    network.load_state_dict(best)
    platt = LogisticRegression(C=1.0).fit(logits(network, dev_x).reshape(-1, 1), dev_y)
    slope, intercept = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    if slope <= 0:
        raise ValueError("The selected classifier does not rank defects positively")
    bundle = torch.load(args.detector, map_location="cpu", weights_only=True)
    bundle.pop("texture_head", None)
    bundle.pop("patch_head", None)
    detector = MaizeDetector.load(args.detector)
    detector.texture_head = None
    detector.share_scale, detector.share_offset = 1.0, 0.0
    detector.patch_head = PatchDefectHead(network, slope, intercept)
    comparison = {}
    if args.new_train:
        texture, texture_auc = fit_texture(train_records + extra, development_records)
        comparison["cnn"] = {
            "development_share_error_pp": 100 * development_error(detector, development_records),
            "oracle_auc": best_auc,
        }
        if texture is not None:
            detector.patch_head = None
            detector.texture_head = texture
            comparison["texture"] = {
                "development_share_error_pp": 100
                * development_error(detector, development_records),
                "oracle_auc": texture_auc,
            }
            if (
                comparison["cnn"]["development_share_error_pp"]
                <= comparison["texture"]["development_share_error_pp"]
            ):
                detector.texture_head = None
                detector.patch_head = PatchDefectHead(network, slope, intercept)
    adjustment = compare_share_adjustment(detector, development_records) if args.new_train else None
    margin, calibration_n = calibration_margin(detector, grade_calibration)
    if detector.texture_head is None:
        bundle["patch_head"] = {
            "weights": network.state_dict(),
            "slope": slope,
            "intercept": intercept,
        }
        head_name = "cnn"
    else:
        texture = detector.texture_head
        bundle["texture_head"] = {
            "offset": torch.from_numpy(texture.offset),
            "scale": torch.from_numpy(texture.scale),
            "coefficients": torch.from_numpy(texture.coefficients),
            "intercept": texture.intercept,
        }
        head_name = "texture"
    source_id = (
        hashlib.sha256(args.new_train.read_bytes() + args.calibration.read_bytes()).hexdigest()[:8]
        if args.new_train
        else None
    )
    bundle["version"] = (
        f"maize-centers-{head_name}-v4-{source_id}" if source_id else "maize-centers-cnn-v4-initial"
    )
    bundle["margin"] = margin
    bundle["share_scale"] = detector.share_scale
    bundle["share_offset"] = detector.share_offset
    path = args.output / "maize_patch_detector.pt"
    torch.save(bundle, path)
    MaizeDetector.load(path)
    report = {
        "version": bundle["version"],
        "epochs": history,
        "selected_phone_epoch": best_epoch,
        "box_oracle_dev_auc": best_auc,
        "candidate_comparison": comparison,
        "selected_head": head_name,
        "share_adjustment": adjustment,
        "lab_and_zhang_training_patches": len(controlled),
        "phone_training_patches": len(phone),
        "phone_training_groups": sorted({row[1] for row in (*train_records, *extra)}),
        "phone_development_groups": sorted(DEV_GROUP),
        "grade_calibration_groups": sorted({r[1] for r in grade_calibration}),
        "grade_calibration_estimates": calibration_n,
        "grade_margin": margin,
        "detector_sha256": hashlib.sha256(args.detector.read_bytes()).hexdigest(),
        "export_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.output / "training.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "epochs"}, indent=2))


if __name__ == "__main__":
    main()
