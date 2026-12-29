"""Cache frozen transformer features for maize kernels and rice tiles."""

from __future__ import annotations

import argparse
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from train_maize_detector import espol, phone_records, read_csv
from train_mango_transfer import build, side

from crop_grading.inference.maize_detector import MaizeDetector
from crop_grading.inference.rice_contrast import analyze_contrast
from crop_grading.inference.rice_sample import RicePhotoError

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "outputs/other-crops"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DETECTOR = (
    ROOT.parent / "research/results/maize-phone-detector-2026-11-21/maize_texture_detector.pt"
)
PHONE = [
    ("paired-phone-maize/harvard/manifest.csv", "test"),
    ("maize-detector-fresh/manifest-reviewed.csv", "test"),
    ("maize-detector-fresh/development/manifest.csv", "train"),
    ("maize-defects-v4/harvard/manifest-train-expanded-reviewed.csv", "train"),
    ("maize-defects-v4/harvard/manifest-calibration-reviewed.csv", "calibration"),
    ("maize-defects-v4/harvard/manifest-test-reviewed.csv", "test"),
]


def square(frame, box, context=1.2, size=256):
    """Square crop around a kernel, keeping its shape and a thin rim of background."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2 * frame.width, (y0 + y1) / 2 * frame.height
    half = max((x1 - x0) * frame.width, (y1 - y0) * frame.height) * context / 2
    region = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    return np.asarray(frame.convert("RGB").crop(region).resize((size, size), Image.BICUBIC))


def maize():
    detector = MaizeDetector.load(DETECTOR)
    crops, rows, photos = [], [], []
    for name, split in PHONE:
        for sample, group, frame, total, bad, boxes in phone_records(RAW / name, split=split):
            frame = ImageOps.exif_transpose(frame).convert("RGB")
            photo = len(photos)
            found = [d for d in detector.detect(frame) if d.category != 2]
            photos.append((sample, group, total, bad, len(found)))
            for box, label in boxes:
                crops.append(square(frame, box))
                rows.append((photo, label, 0))
            for item in found:
                crops.append(square(frame, item.box))
                rows.append((photo, -1, 1))
    for _, frame, entries in espol(RAW / "espol-buyer/manifest.csv")["train"]:
        for box, label, *_ in entries:
            if label in (0, 1):
                crops.append(square(frame, box))
                rows.append((-1, label, 2))
    zhang = RAW / "maize-defects-v4/zhang/images/corn"
    if not zhang.is_dir():
        raise SystemExit("Zhang kernels missing")
    for path in sorted(zhang.rglob("*.jpg")):
        with Image.open(path) as image:
            crops.append(
                np.asarray(ImageOps.pad(image.convert("RGB"), (256, 256), color=(0, 0, 0)))
            )
        rows.append((-1, int("good" not in path.parts), 3))
    np.savez(
        OUT / "maize_crops.npz",
        x=np.stack(crops),
        rows=np.array(rows),
        photos=np.array(photos, dtype=object),
    )
    print("maize", len(crops), "photos", len(photos), flush=True)


def rice_photo(row):
    with Image.open(RAW / "africarice-white" / row["image_path"]) as image:
        frame = ImageOps.exif_transpose(image).convert("RGB")
    frame.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    frame.save(data, "JPEG", quality=85)
    frame = Image.open(data).convert("RGB")
    try:
        geometry = analyze_contrast(frame).vector()
    except RicePhotoError:
        geometry = None
    pixels = np.asarray(frame)
    step = 224
    tiles = [
        pixels[y : y + step, x : x + step]
        for y in range((pixels.shape[0] % step) // 2, pixels.shape[0] - step + 1, step)
        for x in range((pixels.shape[1] % step) // 2, pixels.shape[1] - step + 1, step)
    ]
    return np.stack(tiles), geometry


def rice():
    rows = read_csv(RAW / "africarice-white/manifest.csv")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(rice_photo, rows))
    width = max(len(g) for _, g in results if g is not None)
    np.savez(
        OUT / "rice_tiles.npz",
        x=np.concatenate([t for t, _ in results]),
        photo=np.concatenate([[i] * len(t) for i, (t, _) in enumerate(results)]),
        geometry=np.stack([np.full(width, np.nan) if g is None else g for _, g in results]),
        ids=np.array([r["ID"] for r in rows]),
        group=np.array([r["archive"][-7:-4] for r in rows]),
        count=np.array([int(r["Count"]) for r in rows]),
        broken=np.array([int(r["Broken_Count"]) for r in rows]),
    )
    print("rice tiles", sum(len(t) for t, _ in results), flush=True)


@torch.inference_mode()
def features(images, arch, device, size=None, batch=64):
    model = build(arch)[0].eval().to(device)
    size = size or side(arch)
    mean, std = MEAN.to(device), STD.to(device)
    out = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start : start + batch]).to(device).permute(0, 3, 1, 2) / 255.0
        x = torch.nn.functional.interpolate(x, (size, size), mode="bicubic", antialias=True)
        x = (x.clamp(0, 1) - mean) / std
        views = []
        for view in (x, x.flip(-1), x.flip(-2), x.flip(-1, -2)):
            tokens = model.forward_features(view)
            patches = tokens[:, model.num_prefix_tokens :]
            views.append(torch.cat([tokens[:, 0], patches.mean(1)], 1))
        out.append(torch.stack(views).mean(0).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["maize-crops", "rice-tiles", "features"])
    parser.add_argument("--crop", choices=["maize", "rice"])
    parser.add_argument("--arch", default="dino")
    parser.add_argument("--phone-only", action="store_true", help="skip lab kernels (left as NaN)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.job == "maize-crops":
        return maize()
    if args.job == "rice-tiles":
        return rice()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    source = OUT / ("maize_crops.npz" if args.crop == "maize" else "rice_tiles.npz")
    with np.load(source, allow_pickle=True) as data:
        images = data["x"]
        chosen = data["rows"][:, 2] < 2 if args.phone_only else np.ones(len(images), bool)
    found = features(images[chosen], args.arch, device)
    values = np.full((len(images), found.shape[1]), np.nan, found.dtype)
    values[chosen] = found
    np.save(OUT / f"{args.crop}_{args.arch}.npy", values)
    print(args.crop, args.arch, values.shape, flush=True)


if __name__ == "__main__":
    main()
