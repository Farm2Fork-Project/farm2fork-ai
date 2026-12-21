"""Import the pinned UTFPR and Harvard maize photo releases for evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import lzma
import re
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image, ImageOps

FERREIRA = "aeb254a5e19b4b305efec00563b6f008e07e6ea6"
MIX = {1: 30, 2: 25, 3: 20, 4: 15, 5: 10}
HARVARD_URL = "https://doi.org/10.7910/DVN/IWAUTS"
FIELDS = (
    "sample_id",
    "crop",
    "image_path",
    "sha256",
    "source",
    "source_url",
    "group_id",
    "split",
    "capture",
    "reference_kind",
    "reference_label",
    "total_count",
    "affected_count",
    "reference_share",
    "annotations_path",
    "original_image_path",
    "original_sha256",
    "width",
    "height",
    "original_width",
    "original_height",
    "source_archive_member",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def ferreira_rows(args):
    tree = json.loads(args.tree.read_text(encoding="utf-8"))
    images = [r for r in tree["tree"] if r["path"].startswith("img/dataset/rgb/")]
    if len(images) != 1314:
        raise ValueError("Unexpected number of pinned RGB photos")
    folder = args.output / "images"
    folder.mkdir()
    by_slice = defaultdict(list)
    for entry in images:
        name = Path(entry["path"]).name
        match = re.fullmatch(r"a(\d+)_(\d+)_(\d+)\.jpg", name)
        if not match:
            raise ValueError(f"Unexpected labels at {name}")
        mix, count, _ = map(int, match.groups())
        if mix not in range(1, 12) or count not in range(50, 101, 10):
            raise ValueError(f"Unrecognized source sample label at {name}")
        by_slice[MIX.get(mix, 0), count].append(entry)
    candidates = []
    for (pct, count), entries in sorted(by_slice.items()):
        ordered = sorted(entries, key=lambda row: row["sha"])
        candidates.extend((pct, count, entry) for entry in ordered[: args.per_slice])

    def import_photo(candidate):
        pct, count, entry = candidate
        path = entry["path"]
        url = f"https://raw.githubusercontent.com/ferreiradiego/maize-classification/{FERREIRA}/{path}"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=25) as response:
                    data = response.read(entry["size"] + 1)
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
        blob = f"blob {len(data)}\x00".encode() + data
        if (
            len(data) != entry["size"]
            or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != entry["sha"]
        ):
            raise ValueError(f"Pinned Git byte check failed for {path}")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG" or image.size != (1050, 1050):
                raise ValueError(f"Unexpected image properties at {path}")
            image.load()
        name = Path(path).name
        (folder / name).write_bytes(data)
        return {
            "sample_id": Path(name).stem,
            "crop": "maize",
            "image_path": f"images/{name}",
            "sha256": sha256(data),
            "source": "Ferreira UTFPR 2023",
            "source_url": url,
            "group_id": "utfpr-2023-campaign",
            "split": "test",
            "capture": "ESP32 camera, publisher background-removed RGB",
            "reference_kind": "nominal_count_fraction",
            "reference_label": f"{pct}% nominal defective",
            "total_count": count,
            "reference_share": str(pct / 100),
            "width": 1050,
            "height": 1050,
            "source_archive_member": path,
        }

    with ThreadPoolExecutor(max_workers=8) as executor:
        yield from executor.map(import_photo, candidates)


def read_member(handle, decoder, length):
    result = bytearray()
    while len(result) < length:
        compressed = handle.read(256_000) if decoder.needs_input else b""
        if decoder.needs_input and not compressed:
            return None
        result.extend(decoder.decompress(compressed, max_length=length - len(result)))
    return bytes(result)


def extract_harvard(args):
    from py7zr import SevenZipFile

    paths = {name: args.output / name for name in ("images", "originals", "labels")}
    for path in paths.values():
        path.mkdir()
    with SevenZipFile(args.header) as archive, ZipFile(args.labels) as labels:
        streams = archive.header.main_streams
        blocks = []
        for row in archive.files:
            if row.compressed:
                blocks.append([])
            if row.uncompressed:
                blocks[-1].append(row)
        for block, prefix in zip((1, 2), args.prefix, strict=True):
            coders = streams.unpackinfo.folders[block].coders
            if len(coders) != 1 or coders[0]["method"] != b"!" or len(coders[0]["properties"]) != 1:
                raise ValueError("Expected one LZMA2 stream")
            prop = coders[0]["properties"][0]
            filters = [{"id": lzma.FILTER_LZMA2, "dict_size": (2 | (prop & 1)) << (prop // 2 + 11)}]
            decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)
            with prefix.open("rb") as handle:
                for entry in blocks[block]:
                    data = read_member(handle, decoder, entry.uncompressed)
                    if data is None:
                        break
                    if zlib.crc32(data) != entry.crc32:
                        raise ValueError(f"Published CRC check failed for {entry.filename}")
                    yield phone_photo(data, entry.filename, labels, paths, args.defective_class)


def phone_photo(data, member, labels, paths, defective_class):
    name = Path(member).name
    stem = Path(name).stem
    label_name = stem + ".txt"
    annotation = labels.read("labels/" + label_name)
    boxes = [row.split() for row in annotation.decode().splitlines() if row.strip()]
    if not boxes or any(
        len(r) != 5 or r[0] not in {"0", "1"} or not all(0 <= float(v) <= 1 for v in r[1:])
        for r in boxes
    ):
        raise ValueError(f"Invalid published boxes for {member}")
    affected = sum(int(r[0]) == defective_class for r in boxes)
    (paths["originals"] / name).write_bytes(data)
    (paths["labels"] / label_name).write_bytes(annotation)
    normalized = paths["images"] / name
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "JPEG":
            raise ValueError(f"Expected original JPEG for {member}")
        ow, oh = image.size
        frame = ImageOps.exif_transpose(image).convert("RGB")
        frame.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
        frame.save(normalized, "JPEG", quality=93)
    return {
        "sample_id": stem,
        "crop": "maize",
        "image_path": f"images/{name}",
        "sha256": sha256(normalized.read_bytes()),
        "source": "Kiwoli et al Harvard V1",
        "source_url": HARVARD_URL,
        "group_id": "harvard-" + stem.split("_")[1],
        "split": "test",
        "capture": "Samsung phone, semi-controlled light on white, 2400 px upload derivative",
        "reference_kind": "visible_count",
        "reference_label": "paired expert box counts",
        "total_count": len(boxes),
        "affected_count": affected,
        "annotations_path": f"labels/{label_name}",
        "original_image_path": f"originals/{name}",
        "original_sha256": sha256(data),
        "width": frame.width,
        "height": frame.height,
        "original_width": ow,
        "original_height": oh,
        "source_archive_member": member,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="dataset", required=True)
    utfpr = sub.add_parser("utfpr")
    utfpr.add_argument("--tree", type=Path, required=True)
    utfpr.add_argument("--per-slice", type=int, default=3)
    harvard = sub.add_parser("harvard")
    harvard.add_argument("--header", type=Path, required=True)
    harvard.add_argument("--prefix", type=Path, action="append", required=True)
    harvard.add_argument("--labels", type=Path, required=True)
    harvard.add_argument("--defective-class", type=int, choices=(0, 1), required=True)
    for cmd in (utfpr, harvard):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset == "utfpr" and args.per_slice < 1:
        parser.error("--per-slice must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = list(ferreira_rows(args) if args.dataset == "utfpr" else extract_harvard(args))
    if not rows:
        raise ValueError("No verified photo-label pairs")
    with (args.output / "manifest.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} photo-reference pairs")


if __name__ == "__main__":
    main()
