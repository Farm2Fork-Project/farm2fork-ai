"""Run the four-crop visual grading pilot locally as an HTTP service or CLI."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from mango_buyer_model import MangoVisualModel
from PIL import Image, UnidentifiedImageError
from rice_sample_pilot import IMAGE_FORMATS, MAX_BYTES, MAX_PIXELS, MIME_TYPES

from crop_grading.inference.buyer_grade import (
    GRAIN_METRIC,
    GradeDecision,
    VisualEvidence,
    decide,
    retake,
)
from crop_grading.inference.maize_detector import MaizeDetector
from crop_grading.inference.maize_identity import MaizeIdentityGuard
from crop_grading.inference.rice_contrast import ContrastRiceModel
from crop_grading.inference.rice_sample import RiceCalibration, RicePhotoError, estimate_buyer_photo
from crop_grading.inference.visible_kernels import (
    MAX_MERGED_AREA_FRACTION,
    MIN_INPUT_SIDE,
    KernelModel,
    KernelPhotoError,
    regions,
)

CROPS = ("wheat", "rice", "mango", "maize")
Crop = Literal["wheat", "rice", "mango", "maize"]
SCOPE = "submitted_visible_sample"
GRAIN_RETAKE = (
    "Spread the grains apart on a plain, contrasting surface and take one overhead photo."
)
RICE_RETAKE = "Spread milled white rice apart on a plain blue surface and take one overhead photo."
MANGO_RETAKE = "Take a clear close-up of one mango with its visible surface in focus."
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT.parent / "research" / "results"
DEFAULT_KERNELS = RESULTS / "buyer-grade-kernels-2026-11-21"
DEFAULT_RICE = RESULTS / "rice-public-pilot-2026-11-20-02/rice_calibration.json"
DEFAULT_RICE_POLICY = RESULTS / "buyer-grade-rice-2026-11-21/rice_policy.json"
DEFAULT_MANGO = ROOT / "models/exports/four-crop-candidate-2026-11-20"
DEFAULT_MANGO_POLICY = RESULTS / "buyer-grade-mango-2026-11-21/mango_policy.json"


@dataclass(frozen=True)
class PilotModels:
    wheat: KernelModel
    maize: KernelModel
    rice: RiceCalibration
    rice_margin: float
    mango: MangoVisualModel
    maize_detector: MaizeDetector | None = None
    maize_identity: MaizeIdentityGuard | None = None
    rice_contrast: ContrastRiceModel | None = None

    @classmethod
    def load(
        cls,
        kernels: Path = DEFAULT_KERNELS,
        rice: Path = DEFAULT_RICE,
        rice_policy: Path = DEFAULT_RICE_POLICY,
        mango: Path = DEFAULT_MANGO,
        mango_policy: Path = DEFAULT_MANGO_POLICY,
        maize_detector: Path | None = None,
        maize_identity: MaizeIdentityGuard | None = None,
        rice_contrast: Path | None = None,
    ) -> PilotModels:
        wheat = KernelModel.load(kernels / "wheat_kernel.json")
        maize = KernelModel.load(kernels / "maize_kernel.json")
        if (wheat.crop, maize.crop) != ("wheat", "maize"):
            raise ValueError("Kernel artifacts are assigned to the wrong crop")
        policy = json.loads(rice_policy.read_text(encoding="utf-8"))
        calibration = RiceCalibration.load(rice)
        if (
            policy["calibration_sha256"] != hashlib.sha256(rice.read_bytes()).hexdigest()
            or policy["model_version"] != calibration.version
        ):
            raise ValueError("Rice visual policy does not match its calibration artifact")
        margin = float(policy["validation_error_margin"])
        if not math.isfinite(margin) or not 0 <= margin <= 1:
            raise ValueError("Invalid rice visual policy error margin")
        return cls(
            wheat,
            maize,
            calibration,
            margin,
            MangoVisualModel(mango, mango_policy),
            MaizeDetector.load(maize_detector) if maize_detector else None,
            maize_identity,
            ContrastRiceModel.load(rice_contrast) if rice_contrast else None,
        )


def assess_image(crop: Crop, image: Image.Image, models: PilotModels) -> GradeDecision:
    if crop == "mango":
        grade, _, version = models.mango.assess(image)
        if grade is None:
            return retake(crop, "surface_grade_uncertain", MANGO_RETAKE)
        return decide(VisualEvidence(crop, "visible_surface_class", grade, None, version, 1))
    if crop == "rice":
        if models.rice_contrast is not None:
            return models.rice_contrast.grade(image)
        try:
            count, broken = estimate_buyer_photo(image, models.rice)
        except RicePhotoError as exc:
            reason = "Upload the full-resolution photo with a side of at least 1,600 pixels."
            return retake(
                crop, str(exc), reason if str(exc) == "use_full_resolution" else RICE_RETAKE
            )
        return decide(
            VisualEvidence(
                crop,
                GRAIN_METRIC[crop],
                broken / count,
                models.rice_margin,
                models.rice.version,
                count,
            )
        )
    if crop == "maize" and models.maize_detector is not None:
        if min(image.size) < MIN_INPUT_SIDE:
            return retake(crop, "image_too_small", GRAIN_RETAKE)
        if models.maize_identity is not None:
            passes, _ = models.maize_identity.assess(image)
            if not passes:
                return retake(
                    crop, "crop_uncertain", "Take one clear overhead photo of shelled maize."
                )
        return models.maize_detector.grade(models.maize_detector.detect(image))
    model = models.wheat if crop == "wheat" else models.maize
    try:
        sample = regions(image)
    except KernelPhotoError as exc:
        return retake(crop, str(exc), GRAIN_RETAKE)
    if sample.merged_area_fraction > MAX_MERGED_AREA_FRACTION:
        return retake(crop, "overlapping_kernels", GRAIN_RETAKE)
    return decide(
        VisualEvidence(
            crop,
            GRAIN_METRIC[crop],
            model.share(sample),
            model.error_margin,
            model.version,
            len(sample.patches),
        )
    )


def assess(data: bytes, crop: Crop, models: PilotModels) -> dict:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Photo exceeds the 24 MiB upload limit.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in IMAGE_FORMATS:
                raise HTTPException(415, "Use JPEG, PNG or WebP.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Photo exceeds the 24 megapixel limit.")
            image.load()
            result = assess_image(crop, image, models)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Photo exceeds the 24 megapixel limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(400, "Photo could not be decoded.") from exc
    return {**asdict(result), "scope": SCOPE, "release_status": "research_pilot"}


def create_app(models: PilotModels) -> FastAPI:
    app = FastAPI(title="Farm2Fork buyer visual grading research pilot")
    slots = asyncio.Semaphore(1)

    @app.post("/pilot/buyer-grade")
    async def predict(crop: Annotated[Crop, Form()], image: Annotated[UploadFile, File()]):
        if image.content_type not in MIME_TYPES:
            raise HTTPException(415, "Use JPEG, PNG or WebP.")
        async with slots:
            data = await image.read(MAX_BYTES + 1)
            return await run_in_threadpool(assess, data, crop, models)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=DEFAULT_KERNELS)
    parser.add_argument("--rice", type=Path, default=DEFAULT_RICE)
    parser.add_argument("--rice-policy", type=Path, default=DEFAULT_RICE_POLICY)
    parser.add_argument(
        "--rice-contrast",
        type=Path,
        help="Opt in to the contrasting-background rice research model",
    )
    parser.add_argument("--mango", type=Path, default=DEFAULT_MANGO)
    parser.add_argument("--mango-policy", type=Path, default=DEFAULT_MANGO_POLICY)
    parser.add_argument(
        "--maize-detector", type=Path, help="Opt in to the trained maize research candidate"
    )
    parser.add_argument(
        "--maize-identity", type=Path, help="Opt in to a maize identity referral check"
    )
    parser.add_argument(
        "--clip-weights", type=Path, help="Local CLIP weights for the identity check"
    )
    parser.add_argument(
        "--dino-weights", type=Path, help="Local DINOv2 weights for the hybrid identity check"
    )
    parser.add_argument("--crop", choices=CROPS)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--port", type=int, default=8094)
    args = parser.parse_args()
    if bool(args.crop) != bool(args.image):
        parser.error("Specify both --crop and --image for a one-photo prediction")
    if args.maize_identity and not (args.clip_weights and args.maize_detector):
        parser.error("The maize identity check requires --clip-weights and --maize-detector")
    if (args.clip_weights or args.dino_weights) and not args.maize_identity:
        parser.error("Specify --maize-identity when supplying identity weights")
    identity = (
        MaizeIdentityGuard.load(args.clip_weights, args.maize_identity, args.dino_weights)
        if args.maize_identity
        else None
    )
    models = PilotModels.load(
        args.kernels,
        args.rice,
        args.rice_policy,
        args.mango,
        args.mango_policy,
        args.maize_detector,
        identity,
        args.rice_contrast,
    )
    if args.image:
        try:
            with args.image.open("rb") as photo:
                print(json.dumps(assess(photo.read(MAX_BYTES + 1), args.crop, models), indent=2))
        except (HTTPException, OSError) as exc:
            parser.error(str(exc))
        return

    import uvicorn

    uvicorn.run(create_app(models), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
