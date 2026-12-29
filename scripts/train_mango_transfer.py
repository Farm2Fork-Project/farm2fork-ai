"""Train a mango A/B/C grader on isolated fruit and test transfer to other photo sources."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_grading.inference.mango_fruit import NEUTRAL, isolate

GRADES = "ABC"
CACHE = ROOT / "outputs/mango-crops"
PAIRED = ROOT / "data/raw/paired-phone-mango"
BUNDLE = ROOT / "models/exports/four-crop-candidate-2026-11-20"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# Allowed grades per label. Weak labels only rule grades out.
TARGETS = {
    "A": (1, 0, 0), "B": (0, 1, 0), "C": (0, 0, 1),
    "Healthy": (1, 1, 0), "Stem End Rot": (0, 0, 1),
}  # fmt: skip
CONDITIONS = {"fruitvision": ("Fresh", "Rotten"), "kaggle_freshness": ("FreshMango", "RottenMango")}
DINOV3 = {
    "dinov3s": "vit_small_patch16_dinov3.lvd1689m",
    "dinov3b": "vit_base_patch16_dinov3.lvd1689m",
}
FLOORS = np.arange(0.40, 0.96, 0.05)


def multan(split):
    path = ROOT / f"data/metadata/dedup_{split}_labels.csv"
    with path.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["crop_label"] == "mango"]
    return [(ROOT / r["image_path"], r["grade_label"]) for r in rows]


def external(name):
    with (PAIRED / f"{name}_manifest.csv").open() as handle:
        return [(PAIRED / r["image_path"], r["reference_label"]) for r in csv.DictReader(handle)]


def field():
    folder = ROOT / "data/field_test/mango"
    return [(p, "single" if p.name == "C.webp" else "pile") for p in sorted(folder.iterdir())]


def prepare(path):
    with Image.open(path) as image:
        fruit = isolate(image)
    if fruit is None:
        return np.full((256, 256, 3), 128, np.uint8), False
    return np.asarray(fruit.image), fruit.usable


def load(name, rows):
    """Isolate every photo once; later runs reuse the cached crops."""
    code = (ROOT / "src/crop_grading/inference/mango_fruit.py").read_bytes()
    key = hashlib.sha256(code + repr([(str(p), y) for p, y in rows]).encode()).hexdigest()[:12]
    path = CACHE / f"{name}-{key}.npz"
    if not path.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            output = list(pool.map(prepare, [path for path, _ in rows], chunksize=8))
        np.savez(path, x=np.stack([i for i, _ in output]), usable=np.array([u for _, u in output]))
    with np.load(path) as data:
        images, usable = torch.from_numpy(data["x"]).permute(0, 3, 1, 2), data["usable"]
    return images, usable, np.array([y for _, y in rows])


def side(arch):
    """Input size giving every transformer the same 16 x 16 patch grid."""
    return 256 if arch in DINOV3 else 224


def build(arch):
    if arch == "b0":
        model = timm.create_model("efficientnet_b0", num_classes=0)
        state = torch.load(BUNDLE / "efficientnet_b0.pth", map_location="cpu", weights_only=True)
        state = state.get("model_state_dict", state)
        prefix = "backbone."
        model.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
    else:
        from safetensors.torch import load_file

        if arch in DINOV3:
            model = timm.create_model(
                DINOV3[arch], img_size=side(arch), num_classes=0, global_pool="token"
            )
            state = load_file(ROOT / "models/backbone" / DINOV3[arch] / "model.safetensors")
            state = timm.models.eva.checkpoint_filter_fn(state, model)
        else:
            model = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                img_size=side(arch),
                num_classes=0,
                dynamic_img_size=False,
            )
            state = load_file(BUNDLE / "dinov2_small.safetensors")
            state = timm.models.vision_transformer.checkpoint_filter_fn(state, model)
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"Backbone weights are incomplete: {missing}")
        for parameter in model.parameters():
            parameter.requires_grad = False
        for block in (*model.blocks[-4:], model.norm):
            for parameter in block.parameters():
                parameter.requires_grad = True
    return torch.nn.Sequential(
        model, torch.nn.Dropout(0.3), torch.nn.Linear(model.num_features, len(GRADES))
    )


def augment(x, size=224):
    """Vary pose, exposure, colour cast and sharpness for a whole batch on its device."""
    n, device = len(x), x.device

    def uniform(low, high, *shape):
        return torch.rand(n, *shape, device=device) * (high - low) + low

    angle = uniform(0, 2 * torch.pi)
    scale = uniform(0.95, 1.4)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    cos, sin, shift = angle.cos() * scale, angle.sin() * scale, uniform(-0.08, 0.08, 2)
    theta = torch.stack(
        [
            torch.stack([cos * flip, -sin, shift[:, 0]], 1),
            torch.stack([sin * flip, cos, shift[:, 1]], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, (n, 3, size, size), align_corners=False)
    x = F.grid_sample(x - 128 / 255, grid, align_corners=False) + 128 / 255
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * uniform(0.6, 1.4, 1, 1, 1)
    x = (x - 0.5) * uniform(0.7, 1.35, 1, 1, 1) + 0.5
    x = x * uniform(0.7, 1.3, 1, 1, 1) * uniform(0.88, 1.12, 3, 1, 1)
    # Low-resolution and out-of-focus uploads.
    low = int(torch.randint(80, 200, ())) * size // 224
    soft = F.interpolate(
        F.interpolate(x, size=(low, low), mode="bilinear"), size=(size, size), mode="bilinear"
    )
    x = torch.where(uniform(0, 1, 1, 1, 1) < 0.4, soft, x)
    return (x + torch.randn_like(x) * uniform(0, 0.03, 1, 1, 1)).clamp(0, 1)


def brown(x):
    """Discolour a large, uneven share of the skin, as on fruit that has turned all over."""
    n, device = len(x), x.device

    def uniform(low, high, *shape):
        return torch.rand(n, *shape, device=device) * (high - low) + low

    def noise(cells):
        field = torch.randn(n, 1, cells, cells, device=device)
        return F.interpolate(field, size=x.shape[2:], mode="bilinear")

    skin = ((x - NEUTRAL / 255).abs().amax(1, keepdim=True) > 0.02).float()
    skin = F.avg_pool2d(F.max_pool2d(skin, 5, 1, 2), 5, 1, 2)
    # The offset sets coverage: roughly half of the skin up to nearly all of it.
    cover = torch.sigmoid((noise(4) + 0.5 * noise(9) + uniform(0.2, 2.2, 1, 1, 1)) * 4)
    tint = torch.stack([uniform(0.95, 1.35), uniform(0.75, 0.98), uniform(0.4, 0.75)], 1)
    target = x.mean(1, keepdim=True) * tint[..., None, None] * uniform(0.45, 0.95, 1, 1, 1)
    target = target * (1 + 0.12 * noise(28) + 0.08 * noise(70))
    return (x + (target - x) * cover * skin * uniform(0.6, 0.95, 1, 1, 1)).clamp(0, 1)


def tensor(batch, device):
    batch = batch.to(device).float() / 255 if batch.dtype == torch.uint8 else batch
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (batch - mean) / std


@torch.inference_mode()
def predict(model, images, device, size=224):
    model.eval()
    images = v2.functional.resize(images, [size, size], antialias=True)
    output = []
    for batch in images.split(64):
        views = (batch, batch.flip(3), batch.flip(2), batch.flip((2, 3)))
        output.append(sum(model(tensor(v, device)).softmax(1) for v in views).cpu() / 4)
    return torch.cat(output).numpy()


def fit(arch, strong, weak, epochs, seed, device, browning=0.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(arch).to(device)
    pools = [strong] + ([weak] if weak else [])
    pools = [(x[u], torch.tensor([TARGETS[y] for y in ys[u]]).float()) for x, u, ys in pools]
    trainable = [p for p in model.parameters() if p.requires_grad]
    head = list(model[2].parameters())
    body = [p for p in trainable if all(p is not h for h in head)]
    rate = 2e-4 if arch == "b0" else 2e-5
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": rate}, {"params": head, "lr": 1e-3}], weight_decay=0.02
    )
    steps = len(pools[0][0]) // 24
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [rate, 1e-3], total_steps=steps * epochs, pct_start=0.2
    )
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(pools[0][0]))
        for step in range(steps):
            picks = [order[step * 24 : (step + 1) * 24]]
            picks += [rng.choice(len(p[0]), 12, replace=False) for p in pools[1:]]
            images = torch.cat([p[0][i] for p, i in zip(pools, picks)])
            targets = torch.cat([p[1][i] for p, i in zip(pools, picks)]).to(device)
            images = images.to(device).float() / 255
            if browning:
                chosen = torch.rand(len(images), device=device) < browning
                images = torch.where(chosen[:, None, None, None], brown(images), images)
                spoiled = torch.tensor(TARGETS["C"], device=device).float()
                targets = torch.where(chosen[:, None], spoiled, targets)
            images = augment(images, side(arch))
            logp = F.log_softmax(model(tensor(images, device)), 1)
            loss = -torch.logsumexp(logp + torch.log(targets + 1e-6), 1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
    return model


def graded(probabilities, usable, floor):
    return usable & (probabilities.max(1) >= floor)


def score_grades(p, usable, labels, floor):
    guess = np.array(list(GRADES))[p.argmax(1)]
    shown = graded(p, usable, floor)
    return {
        "photos": len(p),
        "accuracy_all": float((guess == labels).mean()),
        "coverage": float(shown.mean()),
        "accuracy_graded": float((guess == labels)[shown].mean()) if shown.any() else None,
        "graded": int(shown.sum()),
        "correct_graded": int((guess == labels)[shown].sum()),
    }


def score_condition(p, usable, labels, good, bad, floor):
    guess = np.array(list(GRADES))[p.argmax(1)]
    shown = graded(p, usable, floor)
    quality = p[:, 0] - p[:, 2]
    counts = {
        name: {"photos": int((labels == name).sum())}
        | {g: int(((guess == g) & shown & (labels == name)).sum()) for g in GRADES}
        for name in (good, bad)
    }
    damaged = counts[bad]
    return {
        "coverage": float(shown.mean()),
        "auc_all": float(roc_auc_score(labels == good, quality)),
        "auc_graded": float(roc_auc_score((labels == good)[shown], quality[shown]))
        if len(set(labels[shown])) == 2
        else None,
        "damaged_shown_a_or_b": (damaged["A"] + damaged["B"]) / damaged["photos"],
        "counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", choices=("b0", "dino", *DINOV3), required=True)
    parser.add_argument("--no-weak", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--floor", type=float, help="Frozen confidence floor for --final")
    parser.add_argument("--browning", type=float, default=0.0, help="Share of crops browned")
    parser.add_argument("--test-source", choices=tuple(CONDITIONS), default="kaggle_freshness")
    parser.add_argument("--weights", type=Path, help="Reuse trained seeds from an earlier output")
    parser.add_argument("--final", action="store_true", help="Score the reserved test sources")
    args = parser.parse_args()
    if args.final and args.floor is None:
        parser.error("--final needs the --floor chosen on development data")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    start = perf_counter()
    train, val = load("train", multan("train")), load("val", multan("val"))
    weak = None if args.no_weak else load("dhds", external("mangodhds_supplemental"))
    defects = load("defects", external("surface_defects"))
    print(f"loaded {perf_counter() - start:.0f}s", flush=True)
    models = []
    for seed in args.seeds:
        if args.weights:
            model = build(args.arch).to(device)
            path = args.weights / f"mango_{args.arch}_s{seed}.pth"
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            models.append(model)
        else:
            models.append(fit(args.arch, train, weak, args.epochs, seed, device, args.browning))
        torch.save(models[-1].state_dict(), args.output / f"mango_{args.arch}_s{seed}.pth")
        print(f"seed {seed} {perf_counter() - start:.0f}s", flush=True)

    def ensemble(images):
        return np.mean([predict(m, images, device, side(args.arch)) for m in models], axis=0)

    p_val, p_sd = ensemble(val[0]), ensemble(defects[0])
    development = {
        f"{floor:.2f}": {
            "multan_val": score_grades(p_val, val[1], val[2], floor),
            "surface_defects": score_condition(
                p_sd, defects[1], defects[2], "Clear", "Defective", floor
            ),
        }
        for floor in FLOORS
    }
    # FruitVision was the round 1 final test. Once spent, it only informs development.
    if args.test_source != "fruitvision":
        market = load("fruitvision", external("fruitvision"))
        p_market = ensemble(market[0])
        for floor, entry in development.items():
            entry["fruitvision"] = score_condition(
                p_market, market[1], market[2], *CONDITIONS["fruitvision"], float(floor)
            )
    report = {
        "arch": args.arch,
        "weak": not args.no_weak,
        "browning": args.browning,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "development": development,
    }
    if args.final:
        test, fruit, supplied = (
            load("test", multan("test")),
            load(args.test_source, external(args.test_source)),
            load("field", field()),
        )
        p_test, p_fv, p_field = (ensemble(x[0]) for x in (test, fruit, supplied))
        shown = graded(p_field, supplied[1], args.floor)
        report["final"] = {
            "floor": args.floor,
            "multan_test": score_grades(p_test, test[1], test[2], args.floor),
            args.test_source: score_condition(
                p_fv, fruit[1], fruit[2], *CONDITIONS[args.test_source], args.floor
            ),
            "supplied_piles_graded": int((shown & (supplied[2] == "pile")).sum()),
            "supplied_piles": int((supplied[2] == "pile").sum()),
            "weights_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(args.output.glob("*.pth"))
            },
        }
        with (args.output / "predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("source", "image", "label", "usable", "graded", "A", "B", "C"))
            for name, rows, data, p in (
                ("multan_test", multan("test"), test, p_test),
                (args.test_source, external(args.test_source), fruit, p_fv),
                ("supplied", field(), supplied, p_field),
            ):
                on = graded(p, data[1], args.floor)
                for (path, label), usable, use, values in zip(rows, data[1], on, p):
                    writer.writerow(
                        (name, path.relative_to(ROOT), label, usable, use, *values.round(4))
                    )
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    for floor, entry in development.items():
        v = entry.pop("multan_val")
        print(floor, f"val {v['accuracy_graded']} cov {v['coverage']:.2f}", end="")
        for name, r in entry.items():
            print(
                f" | {name} cov {r['coverage']:.2f} auc {r['auc_all']:.3f}"
                f" bad-as-A/B {r['damaged_shown_a_or_b']:.3f}",
                end="",
            )
        print()
    if args.final:
        print(json.dumps(report["final"], indent=2))


if __name__ == "__main__":
    main()
