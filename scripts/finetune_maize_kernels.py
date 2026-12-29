"""Fine-tune DINOv2 Small on maize kernels, leaving whole capture dates out."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from extract_grain_features import MEAN, OUT, STD
from train_mango_transfer import build

FOLDS = [
    ("20250203", "20250208"), ("20250209",), ("20250210",), ("20250211", "20250212"),
    ("20250213",), ("20250215", "20250216"), ("20250225",), ("20250226",),
]  # fmt: skip


def augment(x):
    n, device = len(x), x.device
    angle = torch.rand(n, device=device) * 2 * torch.pi
    scale = 0.9 + torch.rand(n, device=device) * 0.3
    cos, sin, zero = angle.cos() * scale, angle.sin() * scale, torch.zeros(n, device=device)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)
    if torch.rand(()) < 0.5:
        x = x.flip(-1)
    gain = 0.75 + torch.rand(n, 1, 1, 1, device=device) * 0.5
    cast = 1 + torch.randn(n, 3, 1, 1, device=device) * 0.04
    return (x * gain * cast).clamp(0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with np.load(OUT / "maize_crops.npz", allow_pickle=True) as data:
        rows, photos = data["rows"], data["photos"]
        keep = np.flatnonzero(rows[:, 2] < 2)
        images = torch.from_numpy(data["x"][keep]).permute(0, 3, 1, 2)
    images = torch.nn.functional.interpolate(images.float() / 255, (224, 224), mode="bilinear")
    photo, label, kind = rows[keep].T
    date = np.array([photos[i][1].removeprefix("harvard-") for i in photo])
    mean, std = MEAN.to(device), STD.to(device)
    labelled = np.flatnonzero(kind == 0)
    row_of = {int(k): i for i, k in enumerate(labelled)}
    torch.manual_seed(1000 * args.seed)
    frozen = build("dino")[0].eval().to(device)

    @torch.inference_mode()
    def early(x):
        """Output of the untouched part of the network: everything before the last 4 blocks."""
        x = frozen._pos_embed(frozen.patch_embed((x - mean) / std))
        return frozen.blocks[:-4](frozen.norm_pre(x)).half().cpu()

    # One fresh augmentation per kernel per epoch, as in ordinary training, shared across folds.
    cache = torch.stack(
        [
            torch.cat([early(augment(images[c].to(device))) for c in np.array_split(labelled, 20)])
            for _ in range(args.epochs)
        ]
    )
    plain = torch.stack(
        [
            torch.cat(
                [early(v(images[c].to(device))) for c in np.array_split(np.arange(len(keep)), 40)]
            )
            for v in (
                lambda x: x,
                lambda x: x.flip(-1),
                lambda x: x.flip(-2),
                lambda x: x.flip(-1, -2),
            )
        ]
    )
    print("cached", tuple(cache.shape), tuple(plain.shape), flush=True)
    y = torch.from_numpy(label).float()
    logits = np.full(len(rows), np.nan)
    for number, fold in enumerate(FOLDS):
        torch.manual_seed(1000 * args.seed + number)
        started = time.time()
        held = np.isin(date, fold)
        train = np.flatnonzero((kind == 0) & ~held)
        backbone = build("dino")[0]
        tail = torch.nn.Sequential(*backbone.blocks[-4:], backbone.norm).to(device)
        head = torch.nn.Sequential(
            torch.nn.Dropout(0.3), torch.nn.Linear(backbone.num_features, 1)
        ).to(device)
        optimizer = torch.optim.AdamW(
            [{"params": tail.parameters(), "lr": 2e-5}, {"params": head.parameters(), "lr": 1e-3}],
            weight_decay=0.05,
        )
        per_epoch = len(train) // 32
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * per_epoch)
        balance = (label[train] == 0).sum() / (label[train] == 1).sum()
        weight = torch.tensor(float(balance), device=device)
        tail.train(), head.train()
        for epoch in range(args.epochs):
            order = train[torch.randperm(len(train)).numpy()]
            for start in range(0, per_epoch * 32, 32):
                index = order[start : start + 32]
                x = cache[epoch, [row_of[int(i)] for i in index]].to(device).float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    head(tail(x)[:, 0])[:, 0], y[index].to(device), pos_weight=weight
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
        tail.eval(), head.eval()
        target = np.flatnonzero(held)
        with torch.inference_mode():
            for index in np.array_split(target, max(1, len(target) // 64)):
                scores = [
                    head(tail(plain[v, index].to(device).float())[:, 0])[:, 0] for v in range(4)
                ]
                logits[keep[index]] = torch.stack(scores).mean(0).cpu().numpy()
        print(args.seed, fold, len(train), len(target), f"{time.time() - started:.0f}s", flush=True)
    np.save(OUT / f"maize_finetuned_s{args.seed}.npy", logits)


if __name__ == "__main__":
    main()
