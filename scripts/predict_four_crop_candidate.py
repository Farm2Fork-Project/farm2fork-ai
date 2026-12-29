"""Inspect the packaged four-crop grading candidate with CPU inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_crop_models import load_b0, load_dino, normalize
from PIL import Image, ImageOps
from train_four_crop_candidate import whole_image

from crop_grading.constants import GRADE_CLASSES, SUPPORTED_GRADE_CROPS
from crop_grading.inference.four_crop_candidate import load_heads
from scripts.evaluate_field import sha256

MODEL_FILES = {
    "crop_heads": "crop_heads.json",
    "efficientnet_b0": "efficientnet_b0.pth",
    "dinov2_small": "dinov2_small.safetensors",
}


class Candidate:
    """Load hashed weights once, then inspect images with a selected crop."""

    def __init__(self, bundle: Path):
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        self.version = manifest["version"]
        self.paths = {key: bundle / file for key, file in MODEL_FILES.items()}
        for key, path in self.paths.items():
            if sha256(path) != manifest["weights_sha256"][key]:
                raise ValueError(f"Candidate file checksum failed: {path.name}")
        self.heads = load_heads(self.paths["crop_heads"])
        self.encoders = {}

    def _encoder(self, name):
        if name not in self.encoders:
            if name == "b0":
                model, transform = load_b0(self.paths["efficientnet_b0"])
                self.encoders["b0"] = (model.backbone, transform)
            else:
                self.encoders["dino"] = load_dino(self.paths["dinov2_small"])
        return self.encoders[name]

    @torch.inference_mode()
    def grade(self, image: Path, crop: str) -> dict:
        head = self.heads[crop]
        family = head.feature_family
        batch = []
        with Image.open(image) as source:
            if source.width * source.height > 24_000_000:
                raise ValueError("Image exceeds the candidate pixel limit")
            frame = ImageOps.exif_transpose(source).convert("RGB")
        views = [frame] if family.endswith("_center") else [frame, whole_image(frame)]
        names = ("b0", "dino") if family == "combined_views" else (family.split("_", 1)[0],)
        for name in names:
            encoder, transform = self._encoder(name)
            values = encoder(torch.stack([transform(view) for view in views])).cpu().numpy()
            batch.append(normalize(values).reshape(1, -1))
        probabilities = head.probabilities(np.concatenate(batch, axis=1))[0]
        return {
            "crop": crop,
            "modelVersion": self.version,
            "candidateGrade": GRADE_CLASSES[int(probabilities.argmax())],
            "probabilities": dict(zip(GRADE_CLASSES, probabilities.tolist(), strict=True)),
            "trainedGrades": list(head.grades),
            "needsReview": True,
            "reviewReason": "field_release_unverified",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--crop", required=True, choices=SUPPORTED_GRADE_CROPS)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    grader = Candidate(args.bundle)
    print(json.dumps(grader.grade(args.image, args.crop), indent=2))


if __name__ == "__main__":
    main()
