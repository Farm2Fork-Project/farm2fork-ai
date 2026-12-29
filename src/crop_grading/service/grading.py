"""Optional image grading for a farmer-selected, supported crop.

The MVP uses the plain grade-only checkpoint. The crop is supplied and checked,
not predicted. Legacy conditioned weights remain loadable for rollout/rollback.

When no trained checkpoint exists yet the service can still run in an explicit
"untrained" mode so the rest of the platform can be tested end to end. Every
response then carries modelStatus="untrained"; clients must present such a
grade as a preview, never as an assessment. Dropping the trained checkpoint in
place (and restarting) switches to modelStatus="trained" with no API change.
"""

from __future__ import annotations

import hashlib
import io
import threading
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from crop_grading.constants import CROP_LABEL_TO_INDEX, GRADE_CLASSES
from crop_grading.data.transforms import build_eval_transforms
from crop_grading.models.conditioned_model import CropConditionedGradeModel
from crop_grading.models.multitask_model import CropGradingModel
from crop_grading.service.crop_match import CropMatchChecker, CropMatchError
from crop_grading.service.gemini_check import PhotoCheck
from crop_grading.service.mango import MangoGrader, MangoModelError
from crop_grading.service.photo_reference import (
    PhotoReference,
    PhotoReferenceError,
    weights_fingerprint,
)
from crop_grading.service.settings import ServiceSettings
from crop_grading.utils.config import load_config

MODEL_STATUS_TRAINED = "trained"
MODEL_STATUS_UNTRAINED = "untrained"

REVIEW_UNTRAINED_MODEL = "untrained_model"
REVIEW_LOW_CONFIDENCE = "low_confidence"
REVIEW_CROP_MISMATCH = "crop_mismatch"
REVIEW_UNFAMILIAR_PHOTO = "unfamiliar_photo"
REVIEW_PHOTO_CHECK_UNAVAILABLE = "photo_check_unavailable"


class InvalidImageError(ValueError):
    """The upload is not a decodable image."""


class ModelUnavailableError(RuntimeError):
    """No trained checkpoint and untrained mode is disabled."""


@dataclass(frozen=True)
class GradePrediction:
    grade: str
    confidence: float
    probabilities: dict[str, float]
    low_confidence: bool
    photo_similarity: float | None
    # Probability the photo shows the selected crop; None when the check is off.
    crop_match: float | None
    # Set when the grade must not be shown: the farmer retakes or grades manually.
    review_reason: str | None
    model_version: str
    # Which check looked at the crop: "gemini", "clip", or None when neither ran.
    crop_check: str | None = None
    photo_problems: tuple[str, ...] = ()
    # The crop Gemini saw, or "other"; None when it did not answer.
    detected_crop: str | None = None

    @property
    def needs_review(self) -> bool:
        return self.review_reason is not None


class QualityGrader:
    """Loads the model once and grades images thread-safely on CPU/GPU."""

    def __init__(self, settings: ServiceSettings) -> None:
        self._settings = settings
        config = load_config(settings.config_path)
        self.image_size = config.data.image_size
        self.confidence_threshold = config.inference.confidence_threshold
        self._transform = build_eval_transforms(self.image_size)
        self._lock = threading.Lock()

        state = None
        if settings.checkpoint_path.is_file():
            try:
                checkpoint = torch.load(
                    settings.checkpoint_path, map_location="cpu", weights_only=True
                )
                state = checkpoint.get("model_state_dict", checkpoint)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ModelUnavailableError(
                    "The configured model checkpoint could not be loaded."
                ) from exc
            self._conditioned = "crop_embed.weight" in state
            self.status = MODEL_STATUS_TRAINED
            digest = hashlib.sha256(settings.checkpoint_path.read_bytes()).hexdigest()[:8]
        elif settings.allow_untrained:
            torch.manual_seed(0)
            self._conditioned = False
            self.status = MODEL_STATUS_UNTRAINED
            digest = "untrained"
        else:
            raise ModelUnavailableError(
                f"No trained checkpoint at {settings.checkpoint_path} and "
                "ALLOW_UNTRAINED_MODEL is false."
            )

        # Both constructors use pretrained=False: serving never downloads weights.
        parameters = {
            "backbone_name": config.model.backbone,
            "num_crops": config.model.num_crops,
            "num_grades": config.model.num_grades,
            "dropout_rate": config.model.dropout_rate,
            "pretrained": False,
        }
        model = (
            CropConditionedGradeModel(**parameters, crop_embed_dim=settings.crop_embed_dim)
            if self._conditioned
            else CropGradingModel(**parameters)
        )
        if state is not None:
            try:
                model.load_state_dict(state)
            except (RuntimeError, TypeError) as exc:
                raise ModelUnavailableError(
                    "The checkpoint does not match the model configuration."
                ) from exc
        # Only a trained grade-only model has a reference; anything else is
        # graded but always referred, so its grades are never shown as results.
        self.photo_reference: PhotoReference | None = None
        self.photo_reference_error: str | None = None
        if state is not None and not self._conditioned:
            try:
                self.photo_reference = PhotoReference.load(
                    settings.photo_reference_path,
                    weights_fingerprint(state),
                    expected_dimension=model.backbone.num_features,
                )
            except PhotoReferenceError as exc:
                self.photo_reference_error = str(exc)
        elif state is not None:
            self.photo_reference_error = "Photo checks require the grade-only model."

        # Optional: off unless weights are configured. A configured but unloadable
        # model fails startup instead of silently skipping the check.
        self.crop_matcher: CropMatchChecker | None = None
        if settings.crop_match_weights_path is not None:
            try:
                self.crop_matcher = CropMatchChecker.load(
                    settings.crop_match_weights_path, settings.crop_match_min_probability
                )
            except CropMatchError as exc:
                raise ModelUnavailableError(str(exc)) from exc

        # Optional in the same way: replaces the general model for mango only.
        self.mango_grader: MangoGrader | None = None
        if settings.mango_model_dir is not None and "mango" in settings.trained_crops:
            try:
                self.mango_grader = MangoGrader.load(settings.mango_model_dir)
            except MangoModelError as exc:
                raise ModelUnavailableError(str(exc)) from exc

        prefix = "grade-cond" if self._conditioned else "grade-only"
        default_version = f"{prefix}-{config.model.backbone}-{digest}"

        self.version = settings.model_version or default_version
        self._model = model.eval()

    @property
    def trained_crops(self) -> tuple[str, ...]:
        return self._settings.trained_crops

    def grade(
        self, image_bytes: bytes, crop: str, photo_check: PhotoCheck | None = None
    ) -> GradePrediction:
        """`photo_check` replaces the local crop check; without it that check runs if configured."""
        crop = crop.strip().lower()
        if crop not in self.trained_crops:
            raise ValueError(f"Crop '{crop}' is not supported for grading.")
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.verify()  # cheap structural check before a full decode
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise InvalidImageError("The upload is not a supported image.") from exc

        crop_match = (
            None
            if self.crop_matcher is None or photo_check is not None
            else self.crop_matcher.probability(image, crop)
        )
        tensor = self._transform(image).unsqueeze(0)
        crop_index = torch.tensor([CROP_LABEL_TO_INDEX[crop]])
        similarity = None
        with self._lock, torch.no_grad():
            if self._conditioned:
                logits = self._model(tensor, crop_index)
            else:
                features = self._model.backbone(tensor)
                logits = self._model.grade_head(features)
                if self.photo_reference is not None:
                    similarity = self.photo_reference.similarity(F.normalize(features, dim=1)[0])
            probs = F.softmax(logits, dim=1)[0]

        threshold, version, usable = self.confidence_threshold, self.version, None
        if crop == "mango" and self.mango_grader is not None:
            # Similarity above is still reported: clients refuse grades without it.
            with self._lock:
                mango = self.mango_grader.grade(image)
            probs, usable = mango.probabilities, mango.usable
            threshold, version = self.mango_grader.floor, self.mango_grader.version

        best = int(torch.argmax(probs).item())
        confidence = float(probs[best].item())
        low_confidence = confidence < threshold
        return GradePrediction(
            grade=GRADE_CLASSES[best],
            confidence=round(confidence, 4),
            probabilities={g: round(float(p), 4) for g, p in zip(GRADE_CLASSES, probs)},
            low_confidence=low_confidence,
            photo_similarity=None if similarity is None else round(similarity, 4),
            crop_match=None if crop_match is None else round(crop_match, 4),
            review_reason=self._review_reason(
                similarity, low_confidence, crop_match, usable, photo_check, crop
            ),
            model_version=version,
            crop_check=(
                "gemini" if photo_check is not None else None if crop_match is None else "clip"
            ),
            photo_problems=() if photo_check is None else photo_check.problems,
            detected_crop=None if photo_check is None else photo_check.crop,
        )

    def _review_reason(
        self,
        similarity: float | None,
        low_confidence: bool,
        crop_match: float | None,
        usable: bool | None = None,
        photo_check: PhotoCheck | None = None,
        crop: str | None = None,
    ) -> str | None:
        """`usable` is the mango grader's own photo check, or None for the general model."""
        # Preview output never becomes an actionable farmer recommendation.
        if self.status != MODEL_STATUS_TRAINED:
            return REVIEW_UNTRAINED_MODEL
        # Gemini can only refer a photo; a good answer still faces every check below.
        if photo_check is not None:
            if photo_check.crop != crop:
                return REVIEW_CROP_MISMATCH
            if not photo_check.usable:
                return REVIEW_UNFAMILIAR_PHOTO
        if (
            crop_match is not None
            and self.crop_matcher is not None
            and not self.crop_matcher.matches(crop_match)
        ):
            return REVIEW_CROP_MISMATCH
        if self.photo_reference is None or similarity is None:
            return REVIEW_PHOTO_CHECK_UNAVAILABLE
        familiar = similarity >= self.photo_reference.min_similarity if usable is None else usable
        if not familiar:
            return REVIEW_UNFAMILIAR_PHOTO
        if low_confidence:
            return REVIEW_LOW_CONFIDENCE
        return None
