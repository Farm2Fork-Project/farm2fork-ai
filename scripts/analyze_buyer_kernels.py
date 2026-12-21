"""Isolate failure sources using the frozen kernel benchmark and public polygons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from train_buyer_kernels import via_image_patches

from crop_grading.inference.visible_kernels import KernelModel, KernelRegions


def analyze_maize(manifest, model):
    result = []
    for filename, kernels in via_image_patches(manifest, "test"):
        labels, patches = zip(*kernels, strict=True)
        patch_scores = model.probabilities(patches)
        result.append(
            {
                "source_image": filename,
                "evaluated_polygons": len(labels),
                "positive_polygons": sum(labels),
                "reference_share": float(np.mean(labels)),
                "estimated_share_with_source_polygons": model.share(KernelRegions(patches, 0)),
                "within_image_kernel_roc_auc": float(roc_auc_score(labels, patch_scores)),
            }
        )
    return {
        "scope": "Research ablation using publisher-localized kernels, unavailable at upload.",
        "images": result,
        "mean_abs_share_error_pp": 100
        * float(
            np.mean(
                [
                    abs(r["estimated_share_with_source_polygons"] - r["reference_share"])
                    for r in result
                ]
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--espol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = KernelModel.load(args.results / "maize_kernel.json")
    report = json.loads((args.results / "kernel_results.json").read_text(encoding="utf-8"))
    wheat = [r for r in report["results"]["wheat"]["predictions"] if r["split"] == "public_real"]
    data = {
        "wheat": {
            "scope": "Presorted endpoint photos, same runs as the public benchmark.",
            "share_ranges_by_source_grade": {
                g: [min(values), max(values)]
                for g in ("A", "D")
                if (values := [r["estimated_share"] for r in wheat if r["reference_grade"] == g])
            },
            "impurity_only_results": [r for r in wheat if r["reference_grade"] is None],
        },
        "maize": analyze_maize(args.espol, model),
    }
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
