"""Run the one-photo rice research pilot as a CLI or a loopback HTTP service."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from crop_grading.inference.rice_sample import RiceCalibration, RicePhotoError, analyze_photo

MAX_BYTES = 24 * 1024 * 1024
MAX_PIXELS = 24_000_000
MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class RiceMeasurement(BaseModel):
    scope: Literal["visible_white_rice_sample"] = "visible_white_rice_sample"
    modelVersion: str
    status: Literal["estimated", "review"]
    estimatedKernelCount: int | None = None
    estimatedBrokenCount: int | None = None
    estimatedBrokenShareByCountPct: float | None = None
    reviewReason: str | None = None


def assess(data: bytes, calibration: RiceCalibration) -> RiceMeasurement:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Photo exceeds the pilot's 24 MiB upload limit.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in IMAGE_FORMATS:
                raise HTTPException(415, "Use JPEG, PNG or WebP.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Photo exceeds the pilot's pixel limit.")
            geometry = analyze_photo(image)
    except RicePhotoError as exc:
        return RiceMeasurement(
            modelVersion=calibration.version, status="review", reviewReason=str(exc)
        )
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise HTTPException(400, "Photo could not be decoded.") from exc

    if not calibration.applicable(geometry):
        return RiceMeasurement(
            modelVersion=calibration.version,
            status="review",
            reviewReason="outside_public_calibration_range",
        )
    count, broken = calibration.estimate(geometry)
    if count == 0:
        return RiceMeasurement(
            modelVersion=calibration.version, status="review", reviewReason="no_estimate"
        )
    return RiceMeasurement(
        modelVersion=calibration.version,
        status="estimated",
        estimatedKernelCount=count,
        estimatedBrokenCount=broken,
        estimatedBrokenShareByCountPct=round(100 * broken / count, 1),
    )


def create_app(calibration: RiceCalibration) -> FastAPI:
    app = FastAPI(
        title="Farm2Fork rice research pilot",
        description=(
            "Capture one overhead photo of a thin spread of milled white rice on a plain blue "
            "surface. Results estimate visible counts in the photographed sample."
        ),
    )

    @app.post("/pilot/rice/sample", response_model=RiceMeasurement)
    async def predict(
        image: Annotated[UploadFile, File(description="One white-rice sample photo")],
    ) -> RiceMeasurement:
        if image.content_type not in MIME_TYPES:
            raise HTTPException(415, "Use JPEG, PNG or WebP.")
        data = await image.read(MAX_BYTES + 1)
        return await run_in_threadpool(assess, data, calibration)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--image", type=Path, help="Print one prediction as JSON")
    parser.add_argument("--port", type=int, default=8093, help="Loopback port in server mode")
    args = parser.parse_args()
    calibration = RiceCalibration.load(args.calibration)
    if args.image:
        try:
            with args.image.open("rb") as photo:
                print(assess(photo.read(MAX_BYTES + 1), calibration).model_dump_json(indent=2))
        except (OSError, HTTPException) as exc:
            parser.error(str(exc))
        return

    import uvicorn

    uvicorn.run(create_app(calibration), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
