from types import SimpleNamespace

import pytest
from PIL import Image

from crop_grading.inference.buyer_grade import RUBRIC_VERSION
from scripts import intake_partner_maize as intake


def test_blind_stage_keeps_connected_lots_and_sessions_together(tmp_path):
    photos, references = [], []
    layouts = [
        ("lot-a", "day-1"),
        ("lot-a", "day-2"),
        ("lot-b", "day-2"),
        ("lot-c", "day-3"),
        ("lot-d", "day-4"),
    ]
    for i, (lot, capture_group) in enumerate(layouts):
        filename = f"inspected-grade-a-{i}.png"
        Image.new("RGB", (20, 20), (i, i, i)).save(tmp_path / filename)
        photos.append(
            {
                "photo_id": f"photo-{i}",
                "sample_id": f"sample-{i}",
                "lot_id": lot,
                "capture_group_id": capture_group,
                "image_path": filename,
                "capture": "test fixture",
            }
        )
        references.append(
            {
                "sample_id": photos[-1]["sample_id"],
                "lot_id": lot,
                "reference_record_id": f"reference-{i}",
                "reference_kind": "visible_count",
                "reference_label": "visible defects",
                "reference_method": "test fixture",
                "total_count": "20",
                "affected_count": str(i),
            }
        )
    photo_csv, labels = tmp_path / "photos.csv", tmp_path / "references.csv"
    intake.csv_out(photo_csv, intake.PHOTO_FIELDS, photos)
    intake.csv_out(labels, intake.REFERENCE_FIELDS, references)
    args = SimpleNamespace(
        photos=photo_csv,
        references=labels,
        photo_root=tmp_path,
        source="test fixture",
        seed="fixed",
        test_ratio=0.5,
        used=[],
        output=tmp_path / "package",
    )
    intake.stage(args)

    blind_path = args.output / "blind" / "manifest.csv"
    blind = intake.rows(blind_path, intake.BLIND_FIELDS)
    heldout = intake.rows(args.output / "private" / "holdout-key.csv", intake.LABEL_FIELDS)
    development = intake.rows(args.output / "development" / "manifest.csv", intake.LABEL_FIELDS)
    for field in ("lot_id", "capture_group_id"):
        assert not ({row[field] for row in heldout} & {row[field] for row in development})
    assert {row["blind_id"] for row in blind} == {row["blind_id"] for row in heldout}
    assert all(set(row) == set(intake.BLIND_FIELDS) for row in blind)
    assert "inspected-grade" not in blind_path.read_text()
    assert len(blind) + len(development) == len(photos)

    intake.stage(SimpleNamespace(**{**vars(args), "output": tmp_path / "replay"}))
    assert blind_path.read_bytes() == (tmp_path / "replay" / "blind" / "manifest.csv").read_bytes()

    bad_photo_csv = tmp_path / "bad-photos.csv"
    intake.csv_out(bad_photo_csv, intake.PHOTO_FIELDS, [{**photos[0], "lot_id": "wrong-lot"}])
    with pytest.raises(ValueError, match="matching sample and lot"):
        intake.photo_index(bad_photo_csv, tmp_path, intake.reference_index(labels), set())
    with pytest.raises(ValueError, match="Duplicate or previously used"):
        used_hash = intake.digest((tmp_path / photos[0]["image_path"]).read_bytes())
        intake.photo_index(photo_csv, tmp_path, intake.reference_index(labels), {used_hash})


def test_blind_score_reports_severe_count_errors_but_not_mass_grade_matches(tmp_path):
    key, receipt, predictions = (
        tmp_path / name for name in ("key.csv", "receipt.json", "predictions.csv")
    )
    count_ref = {
        "blind_id": "1",
        "sample_id": "one",
        "sha256": "a" * 64,
        "reference_kind": "visible_count",
        "total_count": "20",
        "affected_count": "0",
    }
    mass_ref = {
        "blind_id": "2",
        "sample_id": "two",
        "sha256": "b" * 64,
        "reference_kind": "source_mass_fraction",
        "mass_fraction": "0.40",
    }
    intake.csv_out(key, intake.LABEL_FIELDS, [count_ref, mass_ref])
    intake.json_out(receipt, {"holdout_key_sha256": intake.digest(key.read_bytes())})
    model = {"model_sha256": "0" * 64, "model_version": "test", "rubric_version": RUBRIC_VERSION}
    data = [
        {**ref, **model, "status": "graded", "grade": "D", "estimated_share": "0.9"}
        for ref in (count_ref, mass_ref)
    ]
    intake.csv_out(predictions, intake.PREDICTION_FIELDS, data)
    args = SimpleNamespace(
        key=key,
        receipt=receipt,
        predictions=predictions,
        output=tmp_path / "score.json",
        expected_model_sha256=model["model_sha256"],
    )
    intake.score(args)

    import json

    score = json.loads(args.output.read_text())
    assert score["assigned_grades"] == 2
    assert score["count_comparable_grades"] == 1
    assert score["exact_grade_matches"] == 0
    assert score["errors_two_grades_or_more"] == 1
    assert score["share_mae_pp"] == pytest.approx(90)
    assert score["rows"][1]["reference_grade"] is None

    bad_predictions = tmp_path / "missing.csv"
    intake.csv_out(bad_predictions, intake.PREDICTION_FIELDS, data[:1])
    with pytest.raises(ValueError, match="exactly one row"):
        intake.score(
            SimpleNamespace(
                **{
                    **vars(args),
                    "predictions": bad_predictions,
                    "output": tmp_path / "bad-score.json",
                }
            )
        )
