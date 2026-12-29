"""Runtime settings for the inference service, read from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from crop_grading.constants import SUPPORTED_GRADE_CROPS

ROOT_DIR = Path(__file__).resolve().parents[3]

DEFAULT_TRAINED_CROPS = SUPPORTED_GRADE_CROPS


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT_DIR / candidate


@dataclass(frozen=True)
class ServiceSettings:
    """All knobs the service reads. Defaults match the current training setup."""

    checkpoint_path: Path
    config_path: Path
    official_prices_path: Path
    photo_reference_path: Path
    crop_match_weights_path: Path | None
    crop_match_min_probability: float
    crop_embed_dim: int
    allow_untrained: bool
    service_token: str | None
    max_image_bytes: int
    trained_crops: tuple[str, ...] = field(default=DEFAULT_TRAINED_CROPS)
    model_version: str | None = None
    mango_model_dir: Path | None = None
    gemini_photo_check: bool = False
    gemini_api_key: str | None = field(default=None, repr=False)
    environment: str = "development"

    def __post_init__(self) -> None:
        if self.environment not in {"development", "test", "production"}:
            raise ValueError("APP_ENV must be development, test or production")
        if self.environment == "production":
            if not self.service_token or not self.service_token.strip():
                raise ValueError("AI_SERVICE_TOKEN is required in production")
            if self.allow_untrained:
                raise ValueError("ALLOW_UNTRAINED_MODEL must be false in production")
        if self.gemini_photo_check and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when GEMINI_PHOTO_CHECK is true")
        if self.max_image_bytes <= 0:
            raise ValueError("MAX_IMAGE_BYTES must be positive")
        if not self.trained_crops:
            raise ValueError("MODEL_TRAINED_CROPS must contain a supported crop")
        if any(crop not in SUPPORTED_GRADE_CROPS for crop in self.trained_crops):
            raise ValueError("MODEL_TRAINED_CROPS may only contain wheat,rice,mango,maize")

    @classmethod
    def from_env(cls) -> ServiceSettings:
        crops = os.environ.get("MODEL_TRAINED_CROPS")
        return cls(
            checkpoint_path=_resolve(
                os.environ.get(
                    "MODEL_CHECKPOINT",
                    "models/checkpoints/grade_only_four_crops_dedup_15ep/best_model.pth",
                )
            ),
            config_path=_resolve(
                os.environ.get("MODEL_CONFIG", "configs/grade_only_four_crops_dedup_15ep.yaml")
            ),
            official_prices_path=_resolve(
                os.environ.get("OFFICIAL_PRICES", "configs/official_prices.json")
            ),
            photo_reference_path=_resolve(
                os.environ.get("MODEL_PHOTO_REFERENCE", "reference/photo_reference.npz")
            ),
            crop_match_weights_path=(
                _resolve(os.environ["CROP_MATCH_WEIGHTS"])
                if os.environ.get("CROP_MATCH_WEIGHTS")
                else None
            ),
            crop_match_min_probability=float(os.environ.get("CROP_MATCH_MIN_PROBABILITY", "0.5")),
            crop_embed_dim=int(os.environ.get("MODEL_CROP_EMBED_DIM", "16")),
            allow_untrained=_env_bool("ALLOW_UNTRAINED_MODEL", False),
            service_token=os.environ.get("AI_SERVICE_TOKEN") or None,
            max_image_bytes=int(os.environ.get("MAX_IMAGE_BYTES", str(8 * 1024 * 1024))),
            trained_crops=(
                tuple(c.strip().lower() for c in crops.split(",") if c.strip())
                if crops
                else DEFAULT_TRAINED_CROPS
            ),
            model_version=os.environ.get("MODEL_VERSION") or None,
            mango_model_dir=(
                _resolve(os.environ["MANGO_MODEL_DIR"])
                if os.environ.get("MANGO_MODEL_DIR")
                else None
            ),
            gemini_photo_check=_env_bool("GEMINI_PHOTO_CHECK", False),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip() or None,
            environment=os.environ.get("APP_ENV", "development").strip().lower(),
        )
