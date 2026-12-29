"""Optional mango A-C grader: one whole mango on a plain, pale surface.

Off unless MANGO_MODEL_DIR is set. It grades the isolated fruit with an average
of fine-tuned DINOv2 Small models and never returns D. Piles, boxes, patterned
cloth and dark surfaces are referred for a retake. Accuracy on farmers' phone
photos is unmeasured; see docs/mango-grader.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as TF

GRADES = "ABC"
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
IMAGE_SIZE = 224
MAX_SIDE = 4096  # larger than any evaluated photo; bounds memory on extreme uploads
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class MangoModelError(RuntimeError):
    """The configured mango model cannot be used."""


@dataclass(frozen=True)
class MangoResult:
    probabilities: torch.Tensor  # A, B, C, D; D is always 0
    usable: bool  # one whole fruit on a plain, pale surface


def build_model() -> torch.nn.Module:
    backbone = timm.create_model(
        BACKBONE, pretrained=False, img_size=IMAGE_SIZE, num_classes=0, dynamic_img_size=False
    )
    return torch.nn.Sequential(
        backbone, torch.nn.Dropout(0.3), torch.nn.Linear(backbone.num_features, len(GRADES))
    )


class MangoGrader:
    def __init__(self, models: list[torch.nn.Module], floor: float, version: str) -> None:
        self._models = [model.eval() for model in models]
        self.floor = floor
        self.version = version

    @classmethod
    def load(cls, directory: Path) -> MangoGrader:
        """Load a bundle written by scripts/export_mango_model.py, checking every hash."""
        try:
            # Imported here so the service still starts without scipy when this is off.
            import crop_grading.inference.mango_fruit  # noqa: F401

            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            floor, version = float(manifest["confidenceFloor"]), str(manifest["version"])
            weights = dict(manifest["weightsSha256"])
            if not weights or not 0.7 <= floor < 1 or not version.strip():
                raise ValueError("incomplete manifest")
            models = []
            for name, expected in weights.items():
                path = directory / Path(name).name
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"{path.name} does not match its manifest")
                model = build_model()
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                models.append(model)
        except (ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise MangoModelError(f"The mango model could not be loaded: {exc}") from exc
        return cls(models, floor, version)

    @torch.inference_mode()
    def grade(self, image: Image.Image) -> MangoResult:
        from crop_grading.inference.mango_fruit import CROP_SIDE, NEUTRAL, isolate

        if max(image.size) > MAX_SIDE:
            image = image.copy()
            image.thumbnail((MAX_SIDE, MAX_SIDE))
        fruit = isolate(image)
        if fruit is None:  # always referred; the API still needs a well-formed grade
            crop = Image.new("RGB", (CROP_SIDE, CROP_SIDE), (NEUTRAL,) * 3)
        else:
            crop = fruit.image
        pixels = torch.from_numpy(np.array(crop)).permute(2, 0, 1).unsqueeze(0)
        pixels = TF.resize(pixels, [IMAGE_SIZE, IMAGE_SIZE], antialias=True).float() / 255
        mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD))
        pixels = (pixels - mean) / std
        views = torch.cat([pixels, pixels.flip(3), pixels.flip(2), pixels.flip((2, 3))])
        grades = torch.stack([m(views).softmax(1).mean(0) for m in self._models]).mean(0)
        return MangoResult(
            probabilities=torch.cat([grades, torch.zeros(1)]),
            usable=fruit is not None and fruit.usable,
        )
