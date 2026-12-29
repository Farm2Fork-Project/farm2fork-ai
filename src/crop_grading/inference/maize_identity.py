"""Opt-in mismatch referral for a farmer-selected, shelled maize upload."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps

from crop_grading.service.crop_match import LOGIT_SCALE, CropMatchChecker

SCHEMA = "farm2fork-maize-clip-mismatch-v1"
DINO_SCHEMA = "farm2fork-maize-clip-dino-mismatch-v1"
DINO_ARCHITECTURE = "vit_small_patch14_dinov2.lvd142m"


def _require_weight_hash(path: Path, expected: str, encoder: str) -> None:
    weights_hash = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            weights_hash.update(chunk)
    if weights_hash.hexdigest() != expected:
        raise ValueError(f"Maize identity artifact does not match the {encoder} weights")


def load_dino_encoder(weights: Path):
    import timm
    from safetensors.torch import load_file

    model = timm.create_model(
        DINO_ARCHITECTURE, pretrained=False, num_classes=0, dynamic_img_size=True
    )
    model.load_state_dict(load_file(weights), strict=True)
    data_config = timm.data.resolve_model_data_config(model)
    data_config["input_size"] = (3, 224, 224)
    return model.eval(), timm.data.create_transform(**data_config, is_training=False)


def _unit_features(features: torch.Tensor) -> torch.Tensor | None:
    features = features.reshape(-1).to(dtype=torch.float64)
    if not torch.isfinite(features).all() or torch.count_nonzero(features) == 0:
        return None
    return torch.nn.functional.normalize(features, dim=0)


@dataclass(frozen=True)
class MaizeIdentityGuard:
    """Refer when both frozen identity routes give little maize evidence."""

    checker: CropMatchChecker
    coefficients: torch.Tensor
    intercept: float
    clip_cutoff: float
    linear_cutoff: float
    version: str
    dino_embed: Callable[[Image.Image], torch.Tensor] | None = None

    @classmethod
    def load(
        cls, clip_weights: Path, artifact: Path, dino_weights: Path | None = None
    ) -> MaizeIdentityGuard:
        artifact_bytes = artifact.read_bytes()
        data = json.loads(artifact_bytes)
        schema = data["schema"]
        if schema not in (SCHEMA, DINO_SCHEMA):
            raise ValueError("Expected a maize identity mismatch artifact")
        if schema == DINO_SCHEMA and dino_weights is None:
            raise ValueError("The maize identity artifact requires DINOv2 weights")
        _require_weight_hash(clip_weights, data["weights_sha256"], "CLIP")
        intercept = float(data["intercept"])
        clip_cutoff, linear_cutoff = float(data["clip_cutoff"]), float(data["threshold"])
        coefficients = torch.tensor(data["coefficients"], dtype=torch.float64)
        if (
            coefficients.ndim != 1
            or not torch.isfinite(coefficients).all()
            or not math.isfinite(intercept)
            or not 0 < clip_cutoff <= 1
            or not 0 < linear_cutoff <= 1
        ):
            raise ValueError("Invalid coefficients or cutoffs for the maize identity guard")
        checker = CropMatchChecker.load(clip_weights, clip_cutoff)
        dino_embed = None
        dimensions = checker.class_embeddings.shape[1]
        if schema == DINO_SCHEMA:
            _require_weight_hash(dino_weights, data["dino_weights_sha256"], "DINOv2")
            model, transform = load_dino_encoder(dino_weights)
            dimensions = model.num_features

            def dino_embed(image: Image.Image) -> torch.Tensor:
                return model(transform(image).unsqueeze(0))

        if coefficients.shape != (dimensions,):
            raise ValueError("Maize identity coefficient dimensions do not match the encoder")
        artifact_id = hashlib.sha256(artifact_bytes).hexdigest()[:12]
        return cls(
            checker, coefficients, intercept, clip_cutoff, linear_cutoff, artifact_id, dino_embed
        )

    @torch.inference_mode()
    def assess(self, image: Image.Image) -> tuple[bool, float]:
        """Return the final decision and an uncalibrated score from its model route."""
        frame = ImageOps.exif_transpose(image).convert("RGB")
        features = _unit_features(self.checker.encode_image(frame))
        if features is None:
            return False, 0.0
        embeddings = self.checker.class_embeddings.to(dtype=features.dtype)
        baseline_scores = (LOGIT_SCALE * features @ embeddings.T).softmax(0)
        clip_score = float(baseline_scores[self.checker.class_names.index("maize")])
        if self.dino_embed is not None:
            if clip_score >= self.clip_cutoff:
                return True, clip_score
            features = _unit_features(self.dino_embed(frame))
            if features is None:
                return False, 0.0
        linear_score = float(torch.sigmoid(features @ self.coefficients + self.intercept))
        passes = clip_score >= self.clip_cutoff or linear_score >= self.linear_cutoff
        return passes, linear_score
