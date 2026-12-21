"""Small CPU classifier for visible defects inside a localized maize kernel."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

PATCH_SIDE = 80


def patch_tensor(crop: Image.Image) -> torch.Tensor:
    frame = crop.convert("RGB")
    edge = frame.getpixel((0, 0))
    frame = ImageOps.pad(frame, (PATCH_SIDE, PATCH_SIDE), Image.Resampling.BILINEAR, edge)
    return torch.from_numpy(np.asarray(frame).copy()).permute(2, 0, 1)


class DefectNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for before, after in ((3, 16), (16, 24), (24, 40), (40, 56)):
            layers.extend(
                (
                    nn.Conv2d(before, after, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(after),
                    nn.SiLU(),
                )
            )
        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(112, 1)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        features = self.features(patches)
        pooled = torch.cat((features.mean((2, 3)), features.amax((2, 3))), dim=1)
        return self.output(pooled).squeeze(1)


class PatchDefectHead:
    def __init__(self, network: DefectNet, slope: float, intercept: float):
        if not math.isfinite(slope) or slope <= 0 or not math.isfinite(intercept):
            raise ValueError("Invalid maize probability calibration")
        self.network = network.eval()
        self.slope = slope
        self.intercept = intercept

    @torch.inference_mode()
    def scores(self, crops: list[Image.Image]) -> np.ndarray:
        batches = []
        for start in range(0, len(crops), 48):
            patches = torch.stack([patch_tensor(crop) for crop in crops[start : start + 48]])
            logits = self.network(patches.float() / 255)
            batches.append((logits * self.slope + self.intercept).sigmoid().cpu().numpy())
        return np.concatenate(batches)

    @classmethod
    def load(cls, data: dict) -> PatchDefectHead:
        network = DefectNet()
        network.load_state_dict(data["weights"])
        return cls(network, data["slope"], data["intercept"])
