"""Train a CPU-size maize instance detector on the published ESPOL split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance
from torchvision.ops import box_iou

from crop_grading.inference.maize_detector import (
    GRID,
    SCHEMA,
    SIDE,
    CenterDetector,
    MaizeDetector,
    decode,
    image_tensor,
)

CLASSES = {"good": 0, "defective": 1, "corn_defective": 1, "others": 2}
BACKGROUNDS = ((232, 232, 225), (185, 203, 217), (29, 31, 35), (53, 95, 145), (163, 156, 142))
THRESHOLDS = (0.12, 0.20, 0.30, 0.40, 0.52, 0.65)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def phone_records(manifest, split="test", groups=None):
    for row in read_csv(manifest):
        group = row["group_id"]
        if row["split"] != split or (groups is not None and group not in groups):
            continue
        if row["crop"] != "maize" or row["reference_kind"] != "visible_count":
            raise ValueError(f"Unexpected maize reference for {row['sample_id']}")
        photo = manifest.parent / row["image_path"]
        if hashlib.sha256(photo.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Photo digest mismatch: {photo}")
        with Image.open(photo) as source:
            frame = source.copy()
        boxes = []
        annotations = row.get("annotations_path")
        if annotations and Path(annotations).suffix.lower() == ".txt":
            label_path = manifest.parent / annotations
            for line in label_path.read_text(encoding="utf-8").splitlines():
                category, x, y, w, h = map(float, line.split())
                if category not in {0, 1} or not all(
                    math.isfinite(value) for value in (x, y, w, h)
                ):
                    raise ValueError(f"Invalid YOLO reference: {label_path}")
                boxes.append(((x - w / 2, y - h / 2, x + w / 2, y + h / 2), int(category)))
        total, defective = int(row["total_count"]), int(row["affected_count"])
        if boxes and (len(boxes) != total or sum(cls == 1 for _, cls in boxes) != defective):
            raise ValueError(f"Box reference mismatch: {photo}")
        yield row["sample_id"], group, frame, total, defective, boxes


def espol(manifest):
    records = defaultdict(list)
    annotation_files = {}
    for row in read_csv(manifest):
        path = manifest.parent / row["image_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected ESPOL bytes for {path}")
        annotation_path = manifest.parent / row["annotations_path"]
        if annotation_path not in annotation_files:
            raw = json.loads(annotation_path.read_text(encoding="utf-8"))
            annotation_files[annotation_path] = {entry["filename"]: entry for entry in raw.values()}
        annotations = annotation_files[annotation_path][path.name]["regions"]
        with Image.open(path) as image:
            frame = image.convert("RGB")
        objects = []
        for region in annotations.values() if isinstance(annotations, dict) else annotations:
            shape = region["shape_attributes"]
            category = CLASSES[shape["class_name"]]
            x, y = shape["all_points_x"], shape["all_points_y"]
            points = list(zip(x, y, strict=True))
            pixel_box = (
                max(0, min(x)),
                max(0, min(y)),
                min(frame.width, max(x) + 1),
                min(frame.height, max(y) + 1),
            )
            box = tuple(
                value / axis
                for value, axis in zip(pixel_box, (*frame.size, *frame.size), strict=True)
            )
            objects.append((box, category, pixel_box, points))
        records[row["split"]].append((path.name, frame, objects))
    return records


def donor_patches(records):
    donors = defaultdict(list)
    for _, frame, objects in records:
        for _, category, box, points in objects:
            left, top, right, bottom = box
            if min(right - left, bottom - top) < 5:
                continue
            crop = frame.crop(box).convert("RGBA")
            mask = Image.new("L", crop.size)
            ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in points], fill=255)
            crop.putalpha(mask)
            donors[category].append(crop)
    return donors


def compose(donors, rng, index):
    color = rng.choice(BACKGROUNDS)
    canvas = Image.new("RGB", (SIDE, SIDE), color)
    if index % 23 == 0:
        return canvas, []
    dimension = rng.choice((4, 6, 8, 11, 12))
    cell = SIDE // dimension
    available = [(x, y) for x in range(dimension) for y in range(dimension)]
    rng.shuffle(available)
    count = rng.randint(max(4, len(available) // 3), len(available))
    fraction = rng.choice((0.0, 0.1, 0.25, 0.55, 0.8, 1.0))
    objects = []
    for column, row in available[:count]:
        category = 2 if rng.random() < 0.04 else int(rng.random() < fraction)
        donor = (
            rng.choice(donors[category])
            .copy()
            .rotate(rng.uniform(0, 360), expand=True, resample=Image.Resampling.BILINEAR)
        )
        donor = donor.crop(donor.getbbox())
        size = round(rng.uniform(0.55, 0.93) * cell)
        scale = size / max(donor.size)
        donor = donor.resize(
            tuple(max(2, round(axis * scale)) for axis in donor.size), Image.Resampling.LANCZOS
        )
        x = column * cell + rng.randint(0, cell - donor.width)
        y = row * cell + rng.randint(0, cell - donor.height)
        canvas.paste(donor, (x, y), donor)
        box = tuple(p / SIDE for p in (x, y, x + donor.width, y + donor.height))
        objects.append((box, category))
    return canvas, objects


def augment(frame, objects, rng):
    frame = ImageEnhance.Brightness(frame).enhance(rng.uniform(0.77, 1.22))
    frame = ImageEnhance.Color(frame).enhance(rng.uniform(0.25, 1.25))
    if rng.random() < 0.5:
        frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        objects = [((1 - x1, y0, 1 - x0, y1), category) for (x0, y0, x1, y1), category in objects]
    if rng.random() < 0.5:
        frame = frame.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        objects = [((x0, 1 - y1, x1, 1 - y0), category) for (x0, y0, x1, y1), category in objects]
    return frame, objects


def encode(objects):
    centers = np.zeros((GRID, GRID), dtype=np.float32)
    boxes = np.zeros((GRID, GRID, 4), dtype=np.float32)
    labels = np.full((GRID, GRID), -1, dtype=np.int64)
    for (x0, y0, x1, y1), category in objects:
        width, height = (x1 - x0) * GRID, (y1 - y0) * GRID
        if min(width, height) <= 0:
            continue
        x, y = (x0 + x1) * GRID / 2, (y0 + y1) * GRID / 2
        col, row = min(GRID - 1, int(x)), min(GRID - 1, int(y))
        centers[row, col] = 1
        for yy in range(max(0, row - 1), min(GRID, row + 2)):
            for xx in range(max(0, col - 1), min(GRID, col + 2)):
                distance = (yy - row) ** 2 + (xx - col) ** 2
                centers[yy, xx] = max(centers[yy, xx], math.exp(-distance / 1.4))
        labels[row, col] = category
        boxes[row, col] = x - col, y - row, math.log(width), math.log(height)
    return tuple(torch.from_numpy(a) for a in (centers, boxes, labels))


def loss(outputs, targets):
    keypoints, boxes, classes = outputs
    heat, geometry, labels = targets
    logits = keypoints[:, 0]
    p = logits.sigmoid()
    positives = labels >= 0
    pixel_loss = F.binary_cross_entropy_with_logits(logits, positives.float(), reduction="none")
    weights = torch.where(positives, (1 - p).square(), p.square() * (1 - heat).pow(4))
    result = (weights * pixel_loss).sum() / positives.sum().clamp_min(1)
    if positives.any():
        predicted = boxes.permute(0, 2, 3, 1)[positives]
        loc = torch.cat((predicted[:, :2].sigmoid(), predicted[:, 2:]), dim=1)
        result += 1.5 * F.smooth_l1_loss(loc, geometry[positives])
        choice = classes.permute(0, 2, 3, 1)[positives]
        result += F.cross_entropy(choice, labels[positives])
    return result


def detection_matches(detections, objects):
    if not detections or not objects:
        return []
    ious = box_iou(
        torch.tensor([d.box for d in detections]), torch.tensor([box for box, _ in objects])
    )
    claimed, matches = set(), []
    for i in sorted(range(len(detections)), key=lambda i: -detections[i].score):
        for j in torch.argsort(ious[i], descending=True).tolist():
            if ious[i, j] < 0.5:
                break
            if j not in claimed:
                matches.append((i, j))
                claimed.add(j)
                break
    return matches


@torch.inference_mode()
def validation(network, records, calibration_minimum_count=10):
    network.eval()
    device = next(network.parameters()).device
    predictions = []
    for _, photo, entries in records:
        detections = decode(network(image_tensor(photo).unsqueeze(0).to(device)), min(THRESHOLDS))
        predictions.append((detections, [(box, category) for box, category, *_ in entries]))
    policies = []
    for threshold in THRESHOLDS:
        matched = predicted = reference = 0
        errors = []
        for candidates, objects in predictions:
            detections = [d for d in candidates if d.score >= threshold]
            matched += len(detection_matches(detections, objects))
            predicted += len(detections)
            reference += len(objects)
            kernels = [d for d in detections if d.category != 2]
            gt = [category for _, category in objects if category != 2]
            if len(kernels) >= calibration_minimum_count and gt:
                errors.append(abs(np.mean([d.defect_probability for d in kernels]) - np.mean(gt)))
        policies.append(
            (
                2 * matched / (predicted + reference),
                threshold,
                max([0.05, *errors]) if errors else 1.0,
            )
        )
    return max(policies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--espol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phone-development", type=Path)
    parser.add_argument("--phone-train-group", action="append", default=[])
    parser.add_argument("--phone-val-group", action="append", default=[])
    parser.add_argument("--initialize-from", type=Path)
    args = parser.parse_args()
    train_groups, val_groups = set(args.phone_train_group), set(args.phone_val_group)
    if args.phone_development and (not train_groups or not val_groups or train_groups & val_groups):
        parser.error("Separate phone training and validation groups are required for adaptation")
    if not args.phone_development and (train_groups or val_groups):
        parser.error("Specify the phone development manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(3607)
    rng = random.Random(3607)
    records = espol(args.espol)
    train = [
        (frame.resize((SIDE, SIDE)), [(box, category) for box, category, *_ in entries])
        for _, frame, entries in records["train"]
    ]
    donors = donor_patches(records["train"])
    replicas = [compose(donors, rng, index) for index in range(160)]
    validation_records = records["val"]
    samples = train * 5 + replicas
    version = "maize-centers-espol-v1"
    if args.phone_development:
        adaptation = list(phone_records(args.phone_development, groups=train_groups))
        calibration = list(phone_records(args.phone_development, groups=val_groups))
        if (
            not adaptation
            or not calibration
            or any(not row[-1] for row in (*adaptation, *calibration))
        ):
            raise ValueError("Phone training and validation require annotated photos")
        phone_train = [
            (frame.resize((SIDE, SIDE)), objects) for _, _, frame, _, _, objects in adaptation
        ]
        validation_records = [
            (name, frame, objects) for name, _, frame, _, _, objects in calibration
        ]
        samples = phone_train * 7 + train * 2 + replicas[:48]
        version = "maize-centers-phone-v2"
    network = (
        MaizeDetector.load(args.initialize_from).network
        if args.initialize_from
        else CenterDetector()
    )
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=0.0015 if args.initialize_from else 0.003
    )
    artifact = args.output / "maize_detector.pt"
    history = []
    best = -1.0
    for epoch in range(args.epochs):
        network.train()
        # The original laboratory run started each epoch from the fixed source order.
        epoch_samples = samples if args.phone_development else samples.copy()
        rng.shuffle(epoch_samples)
        epoch_losses = []
        for start in range(0, len(epoch_samples), 8):
            batch = [
                augment(frame, objects, rng) for frame, objects in epoch_samples[start : start + 8]
            ]
            images = torch.stack([image_tensor(frame) for frame, _ in batch])
            targets = [
                torch.stack(group)
                for group in zip(*(encode(objects) for _, objects in batch), strict=True)
            ]
            optimizer.zero_grad(set_to_none=True)
            error = loss(network(images), targets)
            error.backward()
            optimizer.step()
            epoch_losses.append(float(error.detach()))
        score, threshold, margin = validation(
            network, validation_records, 4 if args.phone_development else 10
        )
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(epoch_losses)),
                "validation_box_f1": score,
                "threshold": threshold,
                "grade_margin": margin,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if score > best:
            best = score
            torch.save(
                {
                    "schema": SCHEMA,
                    "weights": network.state_dict(),
                    "threshold": threshold,
                    "margin": float(margin),
                    "version": f"{version}-e{epoch + 1}",
                },
                artifact,
            )
        (args.output / "training.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
    MaizeDetector.load(artifact)


if __name__ == "__main__":
    main()
