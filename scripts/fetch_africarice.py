"""Fetch the labelled white-rice images using bounded ZIP range reads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import struct
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

BUCKET = "https://storage.googleapis.com/unido-afririce/"
REFERENCE_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=186VTl4_zx8MepSGjOBWO0cEtBcZnbydE&export=download&confirm=t"
)
REFERENCE_SHA256 = "334ae8bcc3af5809fd7ec318b7e7433257402fed32d1fab6fa5f3730e171c557"
ARCHIVE_PATTERN = "images-20251223T085919Z-3-{number:03d}.zip"
MAX_RANGE = 24 * 1024 * 1024


class RemoteZip(io.RawIOBase):
    """Seekable public archive connection for reading its ZIP directory."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.version = response.headers.get("x-goog-generation")
        self.tail_start = max(0, self.size - 128 * 1024)
        self.tail = self.fetch(self.tail_start, self.size)

    def fetch(self, start: int, end: int) -> bytes:
        if not 0 <= start < end <= self.size or end - start > MAX_RANGE:
            raise ValueError(f"Unexpected range for {self.url}: {start}-{end}")
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=45) as response:
                    content_range = f"bytes {start}-{end - 1}/{self.size}"
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range") != content_range
                    ):
                        raise ValueError(f"Server did not honor the bounded range for {self.url}")
                    if response.headers.get("x-goog-generation") != self.version:
                        raise ValueError(f"Archive changed during transfer: {self.url}")
                    result = response.read(end - start + 1)
                if len(result) != end - start:
                    raise OSError(f"Incomplete range for {self.url}")
                return result
            except (OSError, urllib.error.URLError):
                if attempt == 2:
                    raise
        raise AssertionError("Unreachable")

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise OSError("Negative seek")
        return self.position

    def read(self, count=-1):
        start = self.position
        end = self.size if count < 0 else min(start + count, self.size)
        if start >= end:
            return b""
        if start >= self.tail_start:
            data = self.tail[start - self.tail_start : end - self.tail_start]
        else:
            data = self.fetch(start, end)
        self.position = end
        return data

    def read_member(self, entry: zipfile.ZipInfo) -> bytes:
        start = entry.header_offset
        raw = self.fetch(start, min(start + entry.compress_size + 4096, self.size))
        if raw[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid ZIP member header: {entry.filename}")
        name_size, extra_size = struct.unpack_from("<HH", raw, 26)
        offset = 30 + name_size + extra_size
        compressed = raw[offset : offset + entry.compress_size]
        if len(compressed) != entry.compress_size:
            compressed = self.fetch(start + offset, start + offset + entry.compress_size)
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(compressed, wbits=-15, bufsize=entry.file_size)
        elif entry.compress_type == zipfile.ZIP_STORED:
            data = compressed
        else:
            raise ValueError(f"Unsupported ZIP compression: {entry.compress_type}")
        if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
            raise ValueError(f"Image CRC failed: {entry.filename}")
        return data


def write_file(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def labels(reference: Path) -> dict[str, dict]:
    cached = reference.is_file()
    if cached:
        source = reference.read_bytes()
    else:
        with urllib.request.urlopen(REFERENCE_URL, timeout=30) as response:
            source = response.read(100_001)
    if hashlib.sha256(source).hexdigest() != REFERENCE_SHA256:
        raise ValueError("AfricaRice reference bundle checksum mismatch")
    if not cached:
        write_file(reference, source)
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        csv_text = z.read("RiceChallenge_final/Data/Train.csv").decode("utf-8-sig")
    return {
        row["ID"]: row for row in csv.DictReader(io.StringIO(csv_text)) if row["Comment"] == "White"
    }


def locate(number: int, sample_ids: set[str]):
    archive = RemoteZip(BUCKET + ARCHIVE_PATTERN.format(number=number))
    with zipfile.ZipFile(archive) as z:
        rows = {}
        for entry in z.infolist():
            path = PurePosixPath(entry.filename)
            if path.suffix.lower() == ".png" and path.stem in sample_ids:
                if path.stem in rows:
                    raise ValueError(f"Duplicate archive member for {path.stem}")
                rows[path.stem] = (archive, entry)
    print(f"Archive {number}: {len(rows)} matches", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    images = out / "images"
    images.mkdir(exist_ok=True)
    white_labels = labels(out / "reference.zip")
    jobs = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for matches in pool.map(lambda n: locate(n, set(white_labels)), range(1, 9)):
            if jobs.keys() & matches.keys():
                raise ValueError("Image ID occurs in multiple archives")
            jobs.update(matches)
        if white_labels.keys() != jobs.keys():
            raise ValueError(f"Missing image IDs: {sorted(white_labels.keys() - jobs.keys())}")

        def save(sample_id):
            archive, entry = jobs[sample_id]
            path = images / f"{sample_id}.png"
            data = path.read_bytes() if path.exists() else b""
            if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
                data = archive.read_member(entry)
                write_file(path, data)
            return {
                "image_path": f"images/{path.name}",
                "image_sha256": hashlib.sha256(data).hexdigest(),
                "archive": archive.url,
                "archive_generation": archive.version,
                "archive_member": entry.filename,
                **white_labels[sample_id],
            }

        manifest = []
        for row in pool.map(save, sorted(jobs)):
            manifest.append(row)
            if len(manifest) % 20 == 0:
                print(f"Verified {len(manifest)}/{len(jobs)} images", flush=True)

    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=list(manifest[0]))
    writer.writeheader()
    writer.writerows(manifest)
    write_file(out / "manifest.csv", csv_text.getvalue().encode("utf-8"))
    print(json.dumps({"labelled_images": len(manifest), "manifest": str(out / "manifest.csv")}))


if __name__ == "__main__":
    main()
