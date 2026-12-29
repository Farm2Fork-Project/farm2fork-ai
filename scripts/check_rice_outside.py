"""Apply the rice transfer model, fitted on all AfricaRice photos, to outside photos."""

from __future__ import annotations

import io
import json

import numpy as np
from extract_grain_features import OUT, RAW, ROOT, features
from PIL import Image, ImageOps
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from train_maize_detector import read_csv

from crop_grading.inference.rice_contrast import analyze_contrast
from crop_grading.inference.rice_sample import RicePhotoError

RESULT = ROOT.parent / "research/results/other-crops-transfer-2026-12-23/rice-outside.json"


def pool(values):
    return np.concatenate([values.mean(0), values.std(0)])


def jpeg(frame, longest=1600):
    frame = frame.copy()
    frame.thumbnail((longest, longest), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    frame.save(data, "JPEG", quality=85)
    return Image.open(data).convert("RGB")


def grain_width(frame):
    """Median grain width in pixels of this frame, or None when grains are not separable."""
    try:
        width = analyze_contrast(frame).features["median_width"]
    except RicePhotoError:
        return None
    return width * max(1, max(frame.size) / 1280)


def tiles(frame, step=224):
    pixels = np.asarray(ImageOps.expand(frame, 0))
    if min(pixels.shape[:2]) < step:
        frame = ImageOps.contain(frame, (step * 4, step * 4))
        frame = frame.resize([max(step, v) for v in frame.size])
        pixels = np.asarray(frame)
    height, width = pixels.shape[:2]
    return np.stack(
        [
            pixels[y : y + step, x : x + step]
            for y in range((height % step) // 2, height - step + 1, step)
            for x in range((width % step) // 2, width - step + 1, step)
        ]
    )


def main():
    with np.load(OUT / "rice_tiles.npz") as data:
        photo, count, broken = data["photo"], data["count"], data["broken"]
    cached = np.load(OUT / "rice_dino.npy")
    x = np.stack([pool(cached[photo == i]) for i in range(len(count))])
    scale = StandardScaler().fit(x)
    z = scale.transform(x)
    model = Ridge(alpha=30).fit(z, broken / count)
    names = [r["image_path"] for r in read_csv(RAW / "africarice-white/manifest.csv")]
    widths = [
        grain_width(jpeg(Image.open(RAW / "africarice-white" / n).convert("RGB")))
        for n in names[::13]
    ]
    target = float(np.median([w for w in widths if w]))
    # Distance to the nearest training photo, as a familiarity check.
    unit = z / np.linalg.norm(z, axis=1, keepdims=True)
    same = unit @ unit.T
    np.fill_diagonal(same, -1)
    familiar = float(np.quantile(same.max(1), 0.02))

    sources = []
    for row in read_csv(RAW / "paired-phone-rice/manifest.csv"):
        truth = int(row["affected_count"]) / int(row["total_count"])
        sources.append((row["sample_id"], RAW / "paired-phone-rice" / row["image_path"], truth))
    ned = RAW / "rice-final-test-2026-11-28/ned-karachi/images"
    sources += [(f"ned-{p.stem}", p, None) for p in sorted(ned.iterdir()) if p.name[0] != "."]
    field = ROOT / "data/field_test/rice"
    sources += [
        (f"supplied-{p.name}", p, None) for p in sorted(field.iterdir()) if p.name[0] != "."
    ]
    rows = []
    for name, path, truth in sources:
        with Image.open(path) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")
        width = grain_width(original)
        frames = {"as_uploaded": jpeg(original)}
        if width:
            ratio = target / width
            size = [max(224, min(4000, round(v * ratio))) for v in original.size]
            frames["resized"] = original.resize(size, Image.Resampling.LANCZOS)
        row = {"id": name, "size": original.size, "reference_share": truth, "grain_width": width}
        for key, frame in frames.items():
            values = pool(features(tiles(frame), "dino", "cpu"))
            v = scale.transform(values[None])
            row[key] = {
                "estimate": float(np.clip(model.predict(v)[0], 0, 1)),
                "similarity": float((unit @ (v[0] / np.linalg.norm(v))).max()),
            }
        rows.append(row)
        print(json.dumps(row), flush=True)
    RESULT.write_text(
        json.dumps({"target_width": target, "familiar_floor": familiar, "photos": rows}, indent=2)
    )
    print("target width", target, "familiarity floor", familiar)


if __name__ == "__main__":
    main()
