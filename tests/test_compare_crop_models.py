import csv

import numpy as np
import pytest

from scripts.compare_crop_models import (
    Sample,
    check_exact_overlap,
    field_splits,
    fit_grade_heads,
    grade_predictions,
)


def _write_field_manifest(root, *, shared_key=None, copy_test_bytes=False):
    manifest = root / "field.csv"
    fields = (
        "image_path",
        "crop_label",
        "grade_label",
        "split",
        "lot_id",
        "session_id",
        "rubric_version",
    )
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "val", "test"):
            image = root / f"{split}.jpg"
            image.write_bytes(b"train" if copy_test_bytes and split == "test" else split.encode())
            row = {
                "image_path": image.name,
                "crop_label": "maize",
                "grade_label": "A",
                "split": split,
                "lot_id": f"lot-{split}",
                "session_id": f"session-{split}",
                "rubric_version": "maize-v1",
            }
            if shared_key and split in {"train", "test"}:
                row[shared_key] = "shared"
            writer.writerow(row)
    return manifest


@pytest.mark.parametrize("key", ["lot_id", "session_id"])
def test_field_split_rejects_shared_lot_or_session(tmp_path, key):
    manifest = _write_field_manifest(tmp_path, shared_key=key)
    with pytest.raises(ValueError, match=rf"{key} shared spans multiple field splits"):
        field_splits(manifest)


def test_field_split_rejects_renamed_duplicate_across_splits(tmp_path):
    splits = field_splits(_write_field_manifest(tmp_path, copy_test_bytes=True))
    assert set(splits) == {"field_train", "field_val", "field_test"}
    with pytest.raises(ValueError, match="Exact image overlaps field_train and field_test"):
        check_exact_overlap(splits)


def test_per_crop_heads_keep_missing_grades_at_zero(tmp_path):
    path = tmp_path / "image.jpg"
    train = [Sample(path, "rice", grade, "") for grade in ("A", "A", "C", "C")]
    features = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    heads = fit_grade_heads(train, features)
    probabilities = grade_predictions(heads, train, features)
    assert probabilities.argmax(axis=1).tolist() == [0, 0, 2, 2]
    assert not probabilities[:, [1, 3]].any()
