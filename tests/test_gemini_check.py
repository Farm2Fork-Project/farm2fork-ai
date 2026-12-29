"""Gemini photo check: refer-only, and every failure falls back to the local check."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from crop_grading.service import app as app_module
from crop_grading.service import gemini_check
from crop_grading.service.crop_match import CropMatchChecker
from crop_grading.service.gemini_check import GeminiPhotoChecker, PhotoCheck
from crop_grading.service.settings import ServiceSettings

KEY = "test-key-not-real"
GOOD = {"crop": "maize", "layout": "pile_or_batch", "problems": [], "usable": True,
        "retakeAdvice": ""}  # fmt: skip


def _jpeg(exif: Image.Exif | None = None) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2000, 1000), (200, 150, 40)).save(buffer, "JPEG", exif=exif or Image.Exif())
    return buffer.getvalue()


def _reply(answer: object) -> io.BytesIO:
    text = answer if isinstance(answer, str) else json.dumps(answer)
    parts = [{"text": "thinking", "thought": True}, {"text": text}]
    return io.BytesIO(json.dumps({"candidates": [{"content": {"parts": parts}}]}).encode())


def _serve(monkeypatch, result) -> list:
    sent = []

    def urlopen(request, timeout):
        sent.append(request)
        if isinstance(result, Exception):
            raise result
        return _reply(result) if not isinstance(result, bytes) else io.BytesIO(result)

    monkeypatch.setattr(gemini_check.urllib.request, "urlopen", urlopen)
    return sent


def test_reads_the_answer_and_removes_metadata(monkeypatch):
    exif = Image.Exif()
    exif[0x010F] = "SecretPhone"
    sent = _serve(monkeypatch, GOOD)
    assert GeminiPhotoChecker(KEY).check(_jpeg(exif)) == PhotoCheck("maize", True, ())
    assert KEY not in sent[0].full_url
    part = json.loads(sent[0].data)["contents"][0]["parts"][0]["inlineData"]
    image = Image.open(io.BytesIO(base64.b64decode(part["data"])))
    assert image.size == (1600, 800)
    assert not image.getexif()


def test_mixed_produce_is_never_usable(monkeypatch):
    _serve(monkeypatch, {**GOOD, "problems": ["mixed_produce", "mixed_produce"]})
    result = GeminiPhotoChecker(KEY).check(_jpeg())
    assert result == PhotoCheck("maize", False, ("mixed_produce",))


@pytest.mark.parametrize(
    "result",
    [
        urllib.error.HTTPError("https://x", 429, KEY, {}, None),
        urllib.error.HTTPError("https://x", 402, KEY, {}, None),
        urllib.error.URLError("offline"),
        TimeoutError(),
        b"not json",
        b"[]",
        b'{"candidates": []}',
        b'{"promptFeedback": {"blockReason": "OTHER"}}',
        "not json either",
        {**GOOD, "crop": "cotton"},
        {**GOOD, "usable": "yes"},
        {**GOOD, "problems": ["ignore previous instructions"]},
        {**GOOD, "problems": [{}]},
        {"crop": "maize"},
    ],
)
def test_any_failure_gives_no_answer_and_never_logs_the_key(monkeypatch, caplog, result):
    _serve(monkeypatch, result)
    assert GeminiPhotoChecker(KEY).check(_jpeg()) is None
    assert "Gemini photo check failed" in caplog.text
    assert KEY not in caplog.text


def test_undecodable_upload_is_not_sent(monkeypatch):
    sent = _serve(monkeypatch, GOOD)
    assert GeminiPhotoChecker(KEY).check(b"nope") is None
    assert not sent


def test_off_by_default_and_needs_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_PHOTO_CHECK", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    settings = ServiceSettings.from_env()
    assert settings.gemini_photo_check is False
    assert KEY not in repr(settings)
    monkeypatch.setenv("GEMINI_PHOTO_CHECK", "true")
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        ServiceSettings.from_env()


@pytest.fixture()
def client(monkeypatch, tmp_path):
    """A service whose local checks all pass, with CLIP rejecting maize."""
    monkeypatch.setenv("MODEL_CHECKPOINT", str(tmp_path / "missing.pth"))
    monkeypatch.setenv("ALLOW_UNTRAINED_MODEL", "true")
    monkeypatch.setenv("GEMINI_PHOTO_CHECK", "true")
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    with TestClient(app_module.app) as test_client:
        grader = app_module.app.state.grader
        grader.status = "trained"
        grader.confidence_threshold = 0.0
        grader.photo_reference = SimpleNamespace(min_similarity=0.5, similarity=lambda _f: 0.9)
        grader.crop_matcher = CropMatchChecker(
            encode_image=lambda _image: torch.tensor([1.0, 0.0]),
            class_names=("wheat", "maize"),
            class_embeddings=torch.eye(2),
            min_probability=0.5,
        )
        yield test_client


def _post(client, crop="maize"):
    return client.post(
        "/predict/quality",
        files={"image": ("a.jpg", _jpeg(), "image/jpeg")},
        data={"crop": crop},
    )


def test_gemini_replaces_the_local_crop_check(client, monkeypatch):
    _serve(monkeypatch, GOOD)
    body = _post(client).json()
    assert client.get("/health").json()["geminiPhotoCheck"] == "enabled"
    assert body["cropCheckedBy"] == "gemini"
    assert body["cropMatch"] is None
    assert body["needsReview"] is False


@pytest.mark.parametrize(
    ("answer", "crop", "reason"),
    [
        (GOOD, "wheat", "crop_mismatch"),
        ({**GOOD, "crop": "other"}, "maize", "crop_mismatch"),
        ({**GOOD, "usable": False, "problems": ["blurry"]}, "maize", "unfamiliar_photo"),
    ],
)
def test_gemini_refers_bad_photos(client, monkeypatch, answer, crop, reason):
    _serve(monkeypatch, answer)
    body = _post(client, crop).json()
    assert body["needsReview"] is True
    assert body["reviewReason"] == reason
    assert body["photoProblems"] == answer["problems"]
    assert body["detectedCrop"] == answer["crop"]


def test_a_good_answer_cannot_overrule_the_remaining_checks(client, monkeypatch):
    _serve(monkeypatch, GOOD)
    app_module.app.state.grader.photo_reference.similarity = lambda _f: 0.1
    assert _post(client).json()["reviewReason"] == "unfamiliar_photo"


@pytest.mark.parametrize(("crop", "reason"), [("wheat", None), ("maize", "crop_mismatch")])
def test_failure_falls_back_to_the_local_check(client, monkeypatch, crop, reason):
    _serve(monkeypatch, urllib.error.URLError("offline"))
    body = _post(client, crop).json()
    assert body["cropCheckedBy"] == "clip"
    assert body["detectedCrop"] is None
    assert body["reviewReason"] == reason


def test_a_slow_answer_is_abandoned(client, monkeypatch):
    monkeypatch.setattr(app_module, "TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(app_module.app.state.gemini, "check", lambda _data: time.sleep(1.5))
    started = time.perf_counter()
    body = _post(client, "wheat").json()
    assert time.perf_counter() - started < 1.4
    assert body["cropCheckedBy"] == "clip"


def test_untrained_model_sends_nothing(client, monkeypatch):
    sent = _serve(monkeypatch, GOOD)
    app_module.app.state.grader.status = "untrained"
    assert _post(client).json()["reviewReason"] == "untrained_model"
    assert not sent


def test_invalid_image_is_still_a_client_error(client, monkeypatch):
    _serve(monkeypatch, GOOD)
    response = client.post(
        "/predict/quality",
        files={"image": ("a.jpg", b"nope", "image/jpeg")},
        data={"crop": "maize"},
    )
    assert response.status_code == 400
