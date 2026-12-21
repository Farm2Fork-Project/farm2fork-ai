"""Inspect one mango photo with the frozen A/B/C EfficientNet research candidate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_crop_models import load_b0, normalize
from train_four_crop_candidate import whole_image

from crop_grading.inference.four_crop_candidate import load_heads
from crop_grading.service.photo_reference import PhotoReference, weights_fingerprint
from scripts.evaluate_field import sha256

GRADES = ("A", "B", "C")
DEFAULT_SCORE = 0.8
POLICY_SCHEMA = "farm2fork-mango-visual-v1"
REFERENCE_PATH = ROOT / "reference" / "photo_reference.npz"
MAX_PIXELS = 24_000_000


def select_mango_grade(
    probabilities: np.ndarray,
    similarity: float,
    min_similarity: float,
    min_score: float = DEFAULT_SCORE,
) -> tuple[str | None, float]:
    if (
        probabilities.shape != (len(GRADES),)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1.0)
    ):
        return None, 0.0
    index = int(probabilities.argmax())
    score = float(probabilities[index])
    if score < min_score or not math.isfinite(similarity) or similarity < min_similarity:
        return None, score
    return GRADES[index], score


class MangoVisualModel:
    """One exposed mango view, supervised on three source appearance levels."""

    def __init__(self, bundle: Path, artifact: Path | None = None):
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        paths = {
            "crop_heads": bundle / "crop_heads.json",
            "efficientnet_b0": bundle / "efficientnet_b0.pth",
            "photo_reference": REFERENCE_PATH,
        }
        hashes = {name: sha256(path) for name, path in paths.items()}
        if any(
            hashes[name] != manifest["weights_sha256"][name]
            for name in paths
            if name != "photo_reference"
        ):
            raise ValueError("Mango bundle checksum mismatch")
        self.min_score = DEFAULT_SCORE
        if artifact is not None:
            policy = json.loads(artifact.read_text(encoding="utf-8"))
            if (
                policy["schema"] != POLICY_SCHEMA
                or policy["weights_sha256"] != hashes
                or policy["output_grades"] != list(GRADES)
            ):
                raise ValueError("Mango policy does not match the loaded bundle")
            self.min_score = policy["min_diagnostic_score"]
            if (
                not isinstance(self.min_score, (float, int))
                or not DEFAULT_SCORE <= self.min_score <= 1
            ):
                raise ValueError("Invalid mango diagnostic score floor")
        full_head = load_heads(paths["crop_heads"])["mango"]
        if full_head.feature_family != "b0_views" or full_head.grades != GRADES:
            raise ValueError("Expected the frozen three-grade, two-view B0 mango head")
        self.head = full_head
        model, self.transform = load_b0(paths["efficientnet_b0"])
        self.reference = PhotoReference.load(
            paths["photo_reference"],
            weights_fingerprint(model.state_dict()),
            expected_dimension=model.backbone.num_features,
        )
        self.encoder = model.backbone
        self.hashes = hashes
        self.version = (
            f"mango-visual-abc-{hashes['crop_heads'][:8]}-"
            f"{hashes['efficientnet_b0'][:8]}-{hashes['photo_reference'][:8]}-"
            f"s{str(self.min_score).replace('.', '')}"
        )

    @torch.inference_mode()
    def inspect(self, image: Image.Image) -> tuple[np.ndarray, float]:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds the mango grader's pixel limit")
        frame = ImageOps.exif_transpose(image).convert("RGB")
        views = torch.stack([self.transform(frame), self.transform(whole_image(frame))])
        values = normalize(self.encoder(views).cpu().numpy())
        probabilities = self.head.probabilities(values.reshape(1, -1))[0, : len(GRADES)]
        similarity = self.reference.similarity(torch.from_numpy(values[0]))
        return probabilities, similarity

    def assess(self, image: Image.Image) -> tuple[str | None, float, str]:
        """Return a grade or review, an uncalibrated confidence score and the model version."""
        probabilities, similarity = self.inspect(image)
        grade, score = select_mango_grade(
            probabilities, similarity, self.reference.min_similarity, self.min_score
        )
        return grade, score, self.version


def read_rows(path: Path, root: Path, source: str) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r["crop_label"] == "mango"]
    output = []
    for row in rows:
        image_path = root / row["image_path"]
        reference = row["grade_label"]
        capture = row.get("archive_path") or image_path.as_posix()
        stamp = re.search(r"20\d{6}", Path(capture).name)
        if "archive_path" in row:
            reference = Path(capture).parent.name
            if reference not in {"1st grade", "2nd grade", "3rd grade"}:
                raise ValueError(f"Unexpected original AFruitDB mango label: {reference}")
        elif reference not in GRADES:
            raise ValueError(f"Unexpected mango appearance label: {reference}")
        output.append(
            {
                "source": source,
                "image_path": str(image_path),
                "sha256": sha256(image_path),
                "source_reference_label": reference,
                "source_capture_date_proxy": stamp[0] if stamp else "",
                "archive_path": row.get("archive_path", ""),
            }
        )
    return output


def benchmark(model: MangoVisualModel, args: argparse.Namespace) -> dict:
    inputs = {
        "multan_validation": (args.validation, ROOT),
        "multan_curated_test": (args.test, ROOT),
        "supplied_photo_diagnostic": (args.diagnostic, args.diagnostic.parent / "images"),
        "afruitdb_transfer_diagnostic": (args.external, args.external.parent),
    }
    rows = []
    report = {}
    for source, (manifest, image_root) in inputs.items():
        results = read_rows(manifest, image_root, source)
        for row in results:
            with Image.open(row["image_path"]) as image:
                probabilities, similarity = model.inspect(image)
            grade, score = select_mango_grade(
                probabilities, similarity, model.reference.min_similarity, model.min_score
            )
            row.update(
                estimate=grade or "",
                raw_abc_prediction=GRADES[int(probabilities.argmax())],
                score=score,
                cosine_similarity=similarity,
            )
        accepted = [row for row in results if row["estimate"]]
        groups = defaultdict(Counter)
        for row in results:
            groups[row["source_capture_date_proxy"]][row["source_reference_label"]] += 1
        report[source] = {
            "photos": len(results),
            "accepted": len(accepted),
            "correct_accepted": None
            if source == "afruitdb_transfer_diagnostic"
            else sum(row["estimate"] == row["source_reference_label"] for row in accepted),
            "source_labels": dict(Counter(row["source_reference_label"] for row in results)),
            "accepted_by_source_label": dict(
                Counter(row["source_reference_label"] for row in accepted)
            ),
            "accepted_grade_pairs_by_source_label": dict(
                Counter(f"{row['source_reference_label']}:{row['estimate']}" for row in accepted)
            ),
            "capture_date_proxies_by_source_label": {key: dict(val) for key, val in groups.items()},
            "manifest_sha256": sha256(manifest),
        }
        rows.extend(results)
    if not rows:
        raise ValueError("No mango evaluation rows")
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--artifact", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--image", type=Path)
    modes.add_argument("--output", type=Path, help="Write benchmark and portable policy.")
    parser.add_argument(
        "--validation", type=Path, default=ROOT / "data/metadata/dedup_val_labels.csv"
    )
    parser.add_argument("--test", type=Path, default=ROOT / "data/metadata/dedup_test_labels.csv")
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--external", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = MangoVisualModel(args.bundle, args.artifact)
    if args.image is not None:
        with Image.open(args.image) as image:
            grade, score, version = model.assess(image)
        print(json.dumps({"grade": grade, "diagnostic_score": score, "model_version": version}))
        return
    if args.diagnostic is None or args.external is None:
        parser.error("--output requires --diagnostic and --external")
    args.output.mkdir(parents=True, exist_ok=False)
    report = benchmark(model, args)
    policy = {
        "schema": POLICY_SCHEMA,
        "output_grades": list(GRADES),
        "weights_sha256": model.hashes,
        "min_diagnostic_score": model.min_score,
    }
    (args.output / "mango_policy.json").write_text(
        json.dumps(policy, indent=2) + "\n", encoding="utf-8"
    )
    results = {
        "model_version": model.version,
        "policy": policy,
        "min_reference_cosine_similarity": model.reference.min_similarity,
        "threshold_basis": "Raw 0.80 chosen from earlier Multan-validation scores. No field calibration.",
        "reference_scope": model.reference.provenance,
        "afruitdb_distinct_ordinal_rubric": True,
        "d_status": "unsupported; no D output and no severe-source-condition model",
        "cohorts": report,
    }
    (args.output / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
