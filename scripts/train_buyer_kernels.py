"""Fit lightweight defect heads and benchmark single-photo wheat and maize grading."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from crop_grading.inference.buyer_grade import CUT_POINTS, VisualEvidence, decide
from crop_grading.inference.visible_kernels import (
    MAX_MERGED_AREA_FRACTION,
    SCHEMA,
    KernelModel,
    KernelPhotoError,
    Patch,
    features,
    isolated_view,
    regions,
)

ROOT = Path(__file__).resolve().parents[1]
STAMP = re.compile(r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}")
RATIOS = (0.0, 0.025, 0.09, 0.12, 0.19, 0.25, 0.36, 0.55, 0.75, 1.0)
BACKGROUNDS = ((38, 62, 97), (239, 236, 228), (22, 22, 23))


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grainset(crop):
    pools, discovered = {}, set()
    for split in ("test", "val", "train"):
        path = ROOT / f"data/metadata/dedup_{split}_labels.csv"
        rows = [row for row in read(path) if row["crop_label"] == crop]
        groups = set()
        pool = {0: [], 1: []}
        for row in rows:
            image_path = ROOT / row["image_path"]
            group_match = STAMP.search(image_path.stem)
            group = group_match[0] if group_match else image_path.stem
            if group in discovered:
                continue
            groups.add(group)
            with Image.open(image_path) as image:
                for side in (0, 1):
                    patch = isolated_view(image, side)
                    if patch is not None:
                        pool[int(row["grade_label"] != "A")].append((image_path.stem, patch))
        discovered.update(groups)
        pools[split] = pool
    return pools


def via_image_patches(manifest, split):
    for row in read(manifest):
        if row["split"] != split:
            continue
        frame_path = manifest.parent / row["image_path"]
        if digest(frame_path) != row["sha256"]:
            raise ValueError(f"ESPOL image digest mismatch: {frame_path}")
        with Image.open(frame_path) as im:
            frame = im.convert("RGB")
        data = json.loads((manifest.parent / row["annotations_path"]).read_text(encoding="utf-8"))
        matching = next(x for x in data.values() if x["filename"] == frame_path.name)
        polygons = matching["regions"]
        result = []
        for item in polygons.values() if isinstance(polygons, dict) else polygons:
            shape = item["shape_attributes"]
            label = shape.get("class_name")
            if label not in {"good", "defective", "corn_defective"}:
                continue
            points = list(zip(shape["all_points_x"], shape["all_points_y"], strict=True))
            left = max(0, min(x for x, _ in points))
            top = max(0, min(y for _, y in points))
            right = min(frame.width, max(x for x, _ in points) + 1)
            bottom = min(frame.height, max(y for _, y in points) + 1)
            if min(right - left, bottom - top) < 5:
                continue
            mask = Image.new("1", (right - left, bottom - top))
            ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in points], fill=1)
            patch = Patch(np.asarray(frame.crop((left, top, right, bottom))), np.asarray(mask))
            if patch.mask.sum() >= 20:
                result.append((int(label != "good"), patch))
        yield frame_path.name, result


def render(pool, index, rng):
    count = rng.choice((30, 42, 54))
    requested = RATIOS[index % len(RATIOS)]
    defective = round(count * requested)
    kernels = [rng.choice(pool[1]) for _ in range(defective)]
    kernels += [rng.choice(pool[0]) for _ in range(count - defective)]
    rng.shuffle(kernels)
    canvas = Image.new("RGB", (960, 720), BACKGROUNDS[index % len(BACKGROUNDS)])
    positions = [(x, y) for y in range(7) for x in range(9)]
    rng.shuffle(positions)
    for (_, patch), (col, row) in zip(kernels, positions, strict=False):
        rgba = Image.fromarray(patch.rgb).convert("RGBA")
        rgba.putalpha(Image.fromarray(patch.mask.astype(np.uint8) * 255))
        rgba.thumbnail((rng.randint(40, 66), rng.randint(39, 61)), Image.Resampling.LANCZOS)
        rgba = rgba.rotate(rng.randint(0, 359), resample=Image.Resampling.BICUBIC, expand=True)
        canvas.paste(
            rgba, (29 + 100 * col + rng.randint(0, 9), 21 + 100 * row + rng.randint(0, 9)), rgba
        )
    return ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.87, 1.13)), count, defective


def review_code(sample):
    return "overlapping_kernels" if sample.merged_area_fraction > MAX_MERGED_AREA_FRACTION else None


def score(frame, model):
    try:
        sample = regions(frame)
    except KernelPhotoError as exc:
        return {
            "detected_count": None,
            "estimated_share": None,
            "grade": None,
            "review_reason": str(exc),
        }
    share = model.share(sample)
    review = review_code(sample)
    decision = decide(
        VisualEvidence(
            model.crop,
            "visible_defect_share",
            share,
            model.error_margin,
            model.version,
            len(sample.patches),
        )
    )
    return {
        "detected_count": len(sample.patches),
        "estimated_share": share,
        "grade": None if review else decision.grade,
        "review_reason": review or (decision.reason_code if decision.grade is None else None),
        "merged_area_fraction": sample.merged_area_fraction,
    }


def reference_grade(crop, fraction):
    return "ABCD"[sum(fraction >= edge for edge in CUT_POINTS[crop])]


def evaluate(rows):
    estimates = [
        r for r in rows if r["estimated_share"] is not None and r["reference_share"] is not None
    ]
    gradeable = [r for r in rows if r["reference_grade"] is not None]
    accepted = [r for r in gradeable if r["grade"]]
    return {
        "images": len(rows),
        "estimates": len(estimates),
        "graded": len(accepted),
        "correct_grade_when_graded": sum(r["grade"] == r["reference_grade"] for r in accepted),
        "grade_accuracy_among_graded": (
            sum(r["grade"] == r["reference_grade"] for r in accepted) / len(accepted)
            if accepted
            else None
        ),
        "reference_grade_counts": {
            g: sum(r["reference_grade"] == g for r in gradeable) for g in "ABCD"
        },
        "defect_fraction_mae_pp_when_estimated": (
            float(
                np.mean([abs(r["estimated_share"] - r["reference_share"]) for r in estimates]) * 100
            )
            if estimates
            else None
        ),
        "kernel_count_mae_when_estimated": (
            float(np.mean([abs(r["detected_count"] - r["reference_count"]) for r in estimates]))
            if estimates
            else None
        ),
    }


def run_crop(crop, real_manifest, output, espol):
    pools = grainset(crop)
    train = [(cls, patch) for cls, rows in pools["train"].items() for _, patch in rows]
    external_train = (
        [row for _, patches in via_image_patches(espol, "train") for row in patches]
        if crop == "maize" and espol
        else []
    )
    train.extend(external_train)
    labels = np.asarray([label for label, _ in train])
    matrix = np.stack([features(patch) for _, patch in train])
    scaler = StandardScaler().fit(matrix)
    clf = LogisticRegression(class_weight="balanced", max_iter=750).fit(
        scaler.transform(matrix), labels
    )
    version_hash = hashlib.sha256(clf.coef_.tobytes() + clf.intercept_.tobytes()).hexdigest()[:10]
    model_args = (
        crop,
        f"{crop}-kernel-{version_hash}",
        scaler.mean_,
        scaler.scale_,
        clf.coef_[0],
        float(clf.intercept_[0]),
    )
    raw_model = KernelModel(*model_args, 1, 0, 0)
    val = []
    rng = random.Random(20261121)
    for index in range(50):
        frame, count, defective = render(pools["val"], index, rng)
        try:
            sample = regions(frame)
        except KernelPhotoError:
            continue
        if not review_code(sample):
            val.append((raw_model.share(sample), defective / count))
    if len(val) < 25:
        raise ValueError(f"Too few synthetic calibration views for {crop}")
    x, y = np.asarray(val).T
    if np.std(x) < 1e-6:
        scale, offset = 0.0, float(y.mean())
    else:
        scale, offset = np.polyfit(x, y, 1)
        if scale < 0:
            scale, offset = 0.0, float(y.mean())
    residual = abs(np.clip(scale * x + offset, 0, 1) - y)
    margin = float(np.quantile(residual, 0.90))
    model = KernelModel(*model_args, float(scale), float(offset), margin)
    artifact = output / f"{crop}_kernel.json"
    record = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(model).items()}
    artifact.write_text(json.dumps({"schema": SCHEMA, **record}, indent=2) + "\n")
    model = KernelModel.load(artifact)
    predicted = []
    rng = random.Random(20261122)
    for index in range(60):
        frame, count, defective = render(pools["test"], index, rng)
        fraction = defective / count
        item = score(frame, model)
        if item["grade"] and not (output / f"{crop}_demo.jpg").exists():
            frame.save(output / f"{crop}_demo.jpg", quality=92)
        predicted.append(
            {
                "sample": f"{crop}-synthetic-{index}",
                "split": "synthetic_test",
                "reference_share": fraction,
                "reference_grade": reference_grade(crop, fraction),
                "reference_count": count,
                **item,
            }
        )
    real_rows = []
    if real_manifest:
        for row in read(real_manifest):
            if row.get("split", "test") != "test":
                continue
            path = real_manifest.parent / row["image_path"]
            count = int(row["clean_count"]) + int(row["defect_count"])
            fraction = int(row["defect_count"]) / count if count else None
            with Image.open(path) as frame:
                item = score(frame, model)
            real_rows.append(
                {
                    "sample": path.name,
                    "split": "public_real",
                    "reference_share": fraction,
                    "reference_grade": reference_grade(crop, fraction)
                    if fraction is not None
                    else None,
                    "reference_count": count,
                    **item,
                }
            )
    return {
        "train_kernel_views": len(train),
        "espol_train_kernel_views": len(external_train),
        "synthetic_calibration_images": len(val),
        "synthetic_uncertainty_margin_pp": margin * 100,
        "synthetic_test": evaluate(predicted),
        "public_real_test": evaluate(real_rows),
        "predictions": predicted + real_rows,
        "artifact_sha256": digest(artifact),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--espol", type=Path)
    parser.add_argument("--wheat-holdout", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifests = {"wheat": args.wheat_holdout, "maize": args.espol}
    results = {}
    for crop, manifest in manifests.items():
        print(f"Training {crop}", flush=True)
        results[crop] = run_crop(crop, manifest, args.output, args.espol)
        summary = {k: v for k, v in results[crop].items() if k != "predictions"}
        print(json.dumps(summary, indent=2), flush=True)
    report = {
        "scope": "Public and synthetic visible-count research data. No verified local lot grades.",
        "GrainSet_manifests_sha256": {
            split: digest(ROOT / f"data/metadata/dedup_{split}_labels.csv")
            for split in ("train", "val", "test")
        },
        "public_real_manifest_sha256": {
            crop: digest(path) for crop, path in manifests.items() if path
        },
        "results": results,
    }
    (args.output / "kernel_results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
