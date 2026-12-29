"""Nested leave-one-group-out scoring of maize and rice transfer candidates.

Rules are fixed in research/results/other-crops-transfer-2026-12-23/PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crop_grading.inference.buyer_grade import VisualEvidence, decide
from crop_grading.inference.maize_detector import texture_features

OUT = Path(__file__).resolve().parents[1] / "outputs/other-crops"
METRIC = {"maize": "visible_defect_share", "rice": "visible_broken_share"}
SEED = 61904


def grade(crop, share, margin, count):
    share = float(np.clip(share, 0, 1))
    return decide(VisualEvidence(crop, METRIC[crop], share, float(margin), "cv", int(count))).grade


def summarize(crop, truth, estimate, margin, count, groups, ids):
    rows = []
    for t, e, m, n, g, i in zip(truth, estimate, margin, count, groups, ids, strict=True):
        rows.append(
            {
                "id": str(i),
                "group": str(g),
                "reference_share": float(t),
                "estimate": float(np.clip(e, 0, 1)),
                "margin": float(min(1, m)),
                "reference_grade": grade(crop, t, 0, n),
                "grade": grade(crop, e, min(1, m), n),
                "point_grade": grade(crop, e, 0, n),
            }
        )
    given = [r for r in rows if r["grade"]]

    def gap(row, key):
        return abs("ABCD".index(row[key]) - "ABCD".index(row["reference_grade"]))

    report = {
        "photos": len(rows),
        "share_mae_pp": 100
        * float(np.mean([abs(r["estimate"] - r["reference_share"]) for r in rows])),
        "median_margin_pp": 100 * float(np.median([r["margin"] for r in rows])),
        "graded": len(given),
        "correct": sum(gap(r, "grade") == 0 for r in given),
        "two_or_more_off": sum(gap(r, "grade") >= 2 for r in given),
        "pairs": dict(Counter(f"{r['reference_grade']}->{r['grade']}" for r in given)),
        "reference_grades": dict(Counter(r["reference_grade"] for r in rows)),
        "no_margin_correct": sum(gap(r, "point_grade") == 0 for r in rows),
        "no_margin_two_or_more_off": sum(gap(r, "point_grade") >= 2 for r in rows),
    }
    return report, rows


def maize_data():
    with np.load(OUT / "maize_crops.npz", allow_pickle=True) as data:
        rows, photos = data["rows"], data["photos"]
    return rows, photos


def fit_kernels(x, y, weight):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=300))
    return model.fit(x, y, logisticregression__sample_weight=weight)


def maize(name, use_lab):
    rows, photos = maize_data()
    x = np.load(OUT / f"maize_{name}.npy")
    photo, label, kind = rows.T
    dates = np.array([p[1] for p in photos])
    truth = np.array([p[3] / p[2] for p in photos], float)
    found = np.array([p[4] for p in photos])
    kernel_date = np.where(photo >= 0, dates[photo], "lab")
    known = kind == 0
    lab = np.isin(kind, (2, 3))
    singles = np.array([d.startswith("harvard-2024") for d in dates])
    held = sorted(set(dates[~singles]))

    def fit(excluded):
        chosen = known & ~np.isin(kernel_date, excluded)
        index = np.flatnonzero(chosen | lab if use_lab else chosen)
        y = label[index]
        source = lab[index]
        weight = np.ones(len(index))
        for part in (source, ~source):  # each source and class counts equally
            for value in (0, 1):
                cell = part & (y == value)
                if cell.any():
                    weight[cell] = len(index) / 4 / cell.sum()
        return fit_kernels(x[index], y, weight)

    def share(prob_of, target):
        return np.array([prob_of[(kind == 1) & (photo == i)].mean() for i in target])

    def raw(model, mask):
        out = np.full(len(x), np.nan)
        out[mask] = model.decision_function(x[mask])
        return out

    logit = np.full(len(x), np.nan)
    estimate, margins = np.full(len(photos), np.nan), np.full(len(photos), np.nan)
    for date in held:
        others = [d for d in held if d != date]
        inner = np.full(len(x), np.nan)
        for other in others:
            mask = kernel_date == other
            inner[mask] = raw(fit([date, other]), mask)[mask]
        usable = known & np.isin(kernel_date, others)
        platt = LogisticRegression(C=1.0).fit(inner[usable, None], label[usable])
        mask = np.isfinite(inner)
        prob = np.full(len(x), np.nan)
        prob[mask] = platt.predict_proba(inner[mask, None])[:, 1]
        calibration = np.flatnonzero(np.isin(dates, others) & (found >= 10))
        errors = np.abs(share(prob, calibration) - truth[calibration])
        target = np.flatnonzero(dates == date)
        mask = kernel_date == date
        logit[mask] = raw(fit([date]), mask)[mask]
        prob = np.full(len(x), np.nan)
        prob[mask] = platt.predict_proba(logit[mask, None])[:, 1]
        measured = target[found[target] > 0]
        estimate[measured] = share(prob, measured)
        margins[target] = np.quantile(errors, 0.9, method="higher")
    scored = known & np.isfinite(logit)
    per_date = {
        d: float(
            roc_auc_score(label[scored & (kernel_date == d)], logit[scored & (kernel_date == d)])
        )
        for d in held
        if len(set(label[scored & (kernel_date == d)])) == 2
    }
    keep = np.flatnonzero(~singles & (found >= 10))
    report, detail = summarize(
        "maize",
        truth[keep],
        estimate[keep],
        margins[keep],
        found[keep],
        dates[keep],
        [photos[i][0] for i in keep],
    )
    return {
        "kernels": int(scored.sum()),
        "kernel_auc": float(roc_auc_score(label[scored], logit[scored])),
        "kernel_auc_by_date": per_date,
        **report,
    }, detail


def rice(name):
    with np.load(OUT / "rice_tiles.npz") as data:
        photo, geometry, ids = data["photo"], data["geometry"], data["ids"]
        group, count, broken = data["group"], data["count"], data["broken"]
    truth = broken / count
    tiles = np.zeros((len(photo), 1)) if name == "geometry" else np.load(OUT / "rice_dino.npy")
    pooled = np.stack(
        [
            np.concatenate([tiles[photo == i].mean(0), tiles[photo == i].std(0)])
            for i in range(len(ids))
        ]
    )
    ok = np.isfinite(geometry).all(1)
    x = {"geometry": geometry, "dino": pooled, "dino+geometry": np.hstack([pooled, geometry])}[name]
    alphas = (0.3, 3, 30, 300, 3000, 30000)
    index = np.flatnonzero(ok)

    def out_of_fold(rows, alpha):
        out = np.full(len(ids), np.nan)
        for g in sorted(set(group[rows])):
            fit, test = rows[group[rows] != g], rows[group[rows] == g]
            scale = StandardScaler().fit(x[fit])
            out[test] = (
                Ridge(alpha=alpha)
                .fit(scale.transform(x[fit]), truth[fit])
                .predict(scale.transform(x[test]))
            )
        return np.abs(np.clip(out[rows], 0, 1) - truth[rows])

    estimate, margin = np.full(len(ids), np.nan), np.full(len(ids), np.nan)
    for g in sorted(set(group)):
        fit, test = index[group[index] != g], index[group[index] == g]
        errors = {a: out_of_fold(fit, a) for a in alphas}
        alpha = min(alphas, key=lambda a: errors[a].mean())
        scale = StandardScaler().fit(x[fit])
        model = Ridge(alpha=alpha).fit(scale.transform(x[fit]), truth[fit])
        estimate[test] = model.predict(scale.transform(x[test]))
        margin[test] = np.quantile(errors[alpha], 0.9, method="higher")
    report, detail = summarize(
        "rice", truth[index], estimate[index], margin[index], count[index], group[index], ids[index]
    )
    return {"not_measurable": int((~ok).sum()), **report}, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", choices=["maize", "rice"])
    parser.add_argument("name")
    parser.add_argument("--lab", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.crop == "maize" and args.name == "texture" and not (OUT / "maize_texture.npy").exists():
        with np.load(OUT / "maize_crops.npz", allow_pickle=True) as data:
            crops = data["x"]
        np.save(
            OUT / "maize_texture.npy",
            np.stack([texture_features(Image.fromarray(c)) for c in crops]),
        )
    report, detail = maize(args.name, args.lab) if args.crop == "maize" else rice(args.name)
    label = f"{args.crop}-{args.name}{'-lab' if args.lab else ''}"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{label}.json").write_text(
        json.dumps({"candidate": label, "summary": report, "photos": detail}, indent=2) + "\n"
    )
    print(label, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
