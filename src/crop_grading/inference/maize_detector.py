"""A compact center-point detector for the one-photo maize research candidate."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.special import expit
from torch import nn

from crop_grading.inference.buyer_grade import GradeDecision, VisualEvidence, decide, retake
from crop_grading.inference.maize_patch_head import PatchDefectHead

SIDE = 256
STRIDE = 4
GRID = SIDE // STRIDE
SCHEMA = "farm2fork-maize-centers-v1"
MIN_GRAINS = 10


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


class ContextBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.spatial = nn.Conv2d(
            channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False
        )
        self.mix = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        return F.silu(x + self.norm(self.mix(self.spatial(x))))


class CenterDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(3, 16, 2),
            conv(16, 32, 2),
            *(ContextBlock(32, dilation) for dilation in (1, 2, 4, 1)),
        )
        self.center = nn.Conv2d(32, 1, 1)
        self.box = nn.Conv2d(32, 4, 1)
        self.quality = nn.Conv2d(32, 3, 1)
        nn.init.constant_(self.center.bias, -2.19)

    def forward(self, x):
        features = self.features(x)
        return self.center(features), self.box(features), self.quality(features)


def image_tensor(image: Image.Image) -> torch.Tensor:
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    resized = oriented.resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float() / 255


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float
    category: int
    defect_probability: float


def crop_kernel(frame: Image.Image, box) -> Image.Image:
    x0, y0, x1, y1 = box
    left = min(frame.width - 1, max(0, round(x0 * frame.width)))
    top = min(frame.height - 1, max(0, round(y0 * frame.height)))
    right = min(frame.width, max(left + 1, round(x1 * frame.width)))
    bottom = min(frame.height, max(top + 1, round(y1 * frame.height)))
    return frame.crop((left, top, right, bottom)).convert("RGB")


def texture_features(crop: Image.Image) -> np.ndarray:
    values = np.asarray(crop.resize((48, 48))).astype(np.float32) / 255
    interior = values[8:-8, 8:-8]
    gray = interior.mean(-1)
    edges = np.hypot(ndimage.sobel(gray, axis=0), ndimage.sobel(gray, axis=1))
    contrast = interior - ndimage.gaussian_filter(interior, (2, 2, 0))
    redblue = interior[:, :, 0] - interior[:, :, 2]
    return np.concatenate(
        (
            np.quantile(interior, (0.05, 0.25, 0.50, 0.75, 0.95), axis=(0, 1)).ravel(),
            np.quantile(redblue, (0.05, 0.5, 0.95)),
            np.quantile(edges, (0.25, 0.50, 0.75, 0.95)),
            np.std(contrast, axis=(0, 1)),
            [min(crop.size) / max(crop.size)],
        )
    )


@dataclass(frozen=True)
class TextureHead:
    offset: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float

    def __post_init__(self):
        for vector in (self.offset, self.scale, self.coefficients):
            if vector.shape != (26,) or not np.isfinite(vector).all():
                raise ValueError("Invalid maize texture head vector")
        if (self.scale <= 0).any() or not np.isfinite(self.intercept):
            raise ValueError("Invalid maize texture head scaling")

    def probabilities(self, frame: Image.Image, boxes) -> np.ndarray:
        rows = np.stack([texture_features(crop_kernel(frame, box)) for box in boxes])
        return expit((rows - self.offset) / self.scale @ self.coefficients + self.intercept)


def decode(outputs, threshold: float) -> list[Detection]:
    logits, geometry, quality = outputs
    scores = logits.sigmoid()
    maxima = scores == F.max_pool2d(scores, 3, stride=1, padding=1)
    ys, xs = torch.where((maxima & (scores >= threshold))[0, 0])
    scores = scores[0, 0, ys, xs]
    offsets = geometry[0, :, ys, xs].T
    classes = quality[0, :, ys, xs].T.softmax(dim=1)
    center = (torch.stack((xs, ys), dim=1) + offsets[:, :2].sigmoid()) / GRID
    halfsize = offsets[:, 2:].clamp(-2, 4).exp() / (2 * GRID)
    boxes = torch.cat((center - halfsize, center + halfsize), dim=1).clamp(0, 1)
    defect = classes[:, 1] / (classes[:, 0] + classes[:, 1]).clamp_min(1e-6)
    return [
        Detection(tuple(box), score, category, probability)
        for box, score, category, probability in zip(
            boxes.tolist(),
            scores.tolist(),
            classes.argmax(dim=1).tolist(),
            defect.tolist(),
            strict=True,
        )
    ]


class MaizeDetector:
    def __init__(
        self,
        network: CenterDetector,
        threshold: float,
        margin: float,
        version: str,
        texture_head: TextureHead | None = None,
        patch_head: PatchDefectHead | None = None,
        share_scale: float = 1.0,
        share_offset: float = 0.0,
    ):
        if not 0 < threshold < 1 or not 0 <= margin <= 1 or not version:
            raise ValueError("Invalid maize detector policy")
        self.network = network.eval()
        self.threshold = threshold
        self.margin = margin
        self.version = version
        self.texture_head = texture_head
        if texture_head is not None and patch_head is not None:
            raise ValueError("Expected one maize defect head")
        self.patch_head = patch_head
        if not np.isfinite((share_scale, share_offset)).all() or share_scale <= 0:
            raise ValueError("Invalid maize share calibration")
        self.share_scale = share_scale
        self.share_offset = share_offset

    @classmethod
    def load(cls, artifact: Path) -> MaizeDetector:
        bundle = torch.load(artifact, map_location="cpu", weights_only=True)
        if bundle["schema"] != SCHEMA:
            raise ValueError("Unsupported maize detector artifact")
        network = CenterDetector()
        network.load_state_dict(bundle["weights"])
        packed_head = bundle.get("texture_head")
        head = None
        if packed_head is not None:
            head = TextureHead(
                *(packed_head[key].numpy() for key in ("offset", "scale", "coefficients")),
                packed_head["intercept"],
            )
        patch_head = PatchDefectHead.load(bundle["patch_head"]) if "patch_head" in bundle else None
        return cls(
            network,
            bundle["threshold"],
            bundle["margin"],
            bundle["version"],
            head,
            patch_head,
            bundle.get("share_scale", 1.0),
            bundle.get("share_offset", 0.0),
        )

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[Detection]:
        device = next(self.network.parameters()).device
        detections = decode(
            self.network(image_tensor(image).unsqueeze(0).to(device)), self.threshold
        )
        if self.texture_head is None and self.patch_head is None:
            return detections
        oriented = ImageOps.exif_transpose(image)
        indices = [i for i, item in enumerate(detections) if item.category != 2]
        if indices:
            boxes = [detections[i].box for i in indices]
            if self.patch_head is not None:
                probabilities = self.patch_head.scores(
                    [crop_kernel(oriented, box) for box in boxes]
                )
            else:
                probabilities = self.texture_head.probabilities(oriented, boxes)
            for i, probability in zip(indices, probabilities, strict=True):
                detections[i] = replace(
                    detections[i],
                    category=int(probability >= 0.5),
                    defect_probability=float(probability),
                )
        return detections

    def grade(self, detections: list[Detection]) -> GradeDecision:
        kernels = [item for item in detections if item.category != 2]
        if len(kernels) < MIN_GRAINS:
            return retake(
                "maize", "too_few_kernels", "Spread a handful of maize and take one overhead photo."
            )
        share = self.defect_share(kernels)
        return decide(
            VisualEvidence(
                "maize", "visible_defect_share", share, self.margin, self.version, len(kernels)
            )
        )

    def defect_share(self, kernels: list[Detection]) -> float:
        raw = sum(item.defect_probability for item in kernels) / len(kernels)
        return min(1.0, max(0.0, raw * self.share_scale + self.share_offset))
