"""Score fine-tuned maize kernel logits with date-held-out calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_grain_transfer import OUT, maize_data, summarize
from finetune_maize_kernels import FOLDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, photos = maize_data()
    photo, label, kind = rows.T
    logit = np.mean([np.load(OUT / f"maize_finetuned_s{s}.npy") for s in args.seeds], axis=0)
    date = np.array([p[1].removeprefix("harvard-") for p in photos])
    truth = np.array([p[3] / p[2] for p in photos], float)
    found = np.array([p[4] for p in photos])
    fold = np.array([next((i for i, f in enumerate(FOLDS) if d in f), -1) for d in date])
    known = (kind == 0) & np.isfinite(logit)
    of = np.where(photo >= 0, fold[photo], -1)
    estimate, margin = np.full(len(photos), np.nan), np.full(len(photos), np.nan)

    def shares(platt, target):
        return np.array(
            [
                platt.predict_proba(logit[(kind == 1) & (photo == i), None])[:, 1].mean()
                for i in target
            ]
        )

    for number in range(len(FOLDS)):
        others = known & (of != number)
        # Margin photos use a calibration that also leaves their own fold out.
        errors = []
        for other in set(range(len(FOLDS))) - {number}:
            fit = others & (of != other)
            platt = LogisticRegression(C=1.0).fit(logit[fit, None], label[fit])
            target = np.flatnonzero((fold == other) & (found >= 10))
            if len(target):
                errors.extend(abs(shares(platt, target) - truth[target]))
        platt = LogisticRegression(C=1.0).fit(logit[others, None], label[others])
        target = np.flatnonzero((fold == number) & (found > 0))
        estimate[target] = shares(platt, target)
        margin[target] = np.quantile(errors, 0.9, method="higher")
    keep = np.flatnonzero((fold >= 0) & (found >= 10))
    report, detail = summarize(
        "maize",
        truth[keep],
        estimate[keep],
        margin[keep],
        found[keep],
        date[keep],
        [photos[i][0] for i in keep],
    )
    auc = {
        "/".join(f): float(roc_auc_score(label[known & (of == i)], logit[known & (of == i)]))
        for i, f in enumerate(FOLDS)
    }
    report = {
        "seeds": args.seeds,
        "kernel_auc": float(roc_auc_score(label[known], logit[known])),
        "kernel_auc_by_fold": auc,
        **report,
    }
    name = "maize-finetuned-" + "".join(map(str, args.seeds))
    (args.output / f"{name}.json").write_text(
        json.dumps({"candidate": name, "summary": report, "photos": detail}, indent=2) + "\n"
    )
    print(name, json.dumps(report))


if __name__ == "__main__":
    main()
