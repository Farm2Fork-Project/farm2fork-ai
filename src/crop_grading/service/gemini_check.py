"""Optional photo check by Gemini: which crop is shown and whether the photo is usable.

Off unless GEMINI_PHOTO_CHECK is true. It never grades: Gemini failed the project's
grading test. Any failure returns None and the service uses its local crop check.
Evidence and limits: docs/gemini-photo-check.md.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass

from PIL import Image, ImageOps

from crop_grading.constants import SUPPORTED_GRADE_CROPS

logger = logging.getLogger(__name__)

MODEL = "gemini-3.8-flash"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
# The backend gives up after 20 s and local grading still has to run afterwards.
TIMEOUT_SECONDS = 12.0
MAX_SIDE = 1600

PROBLEMS = (
    "blurry",
    "too_dark",
    "too_bright",
    "too_far",
    "obstructed",
    "mixed_produce",
    "watermark_or_graphic",
    "low_resolution",
)
# The prompt and schema are the ones tested on 25 December 2026. Retest after any change.
PROMPT = """You check photos that farmers in Pakistan upload when listing produce for sale.
Describe only what is visible. Name the main produce in the photo. If it is not wheat grain, rice grain,
mango or maize (corn), answer "other". List any problem that would stop a careful person judging its
quality, and give one short, practical instruction for a better photo, or an empty string if none is needed."""
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "crop": {"type": "STRING", "enum": [*SUPPORTED_GRADE_CROPS, "other"]},
        "layout": {
            "type": "STRING",
            "enum": ["single_item", "few_items", "pile_or_batch", "other"],
        },
        "problems": {"type": "ARRAY", "items": {"type": "STRING", "enum": list(PROBLEMS)}},
        "usable": {"type": "BOOLEAN"},
        "retakeAdvice": {"type": "STRING"},
    },
    "required": ["crop", "layout", "problems", "usable", "retakeAdvice"],
}


@dataclass(frozen=True)
class PhotoCheck:
    crop: str  # a supported crop, or "other"
    usable: bool
    problems: tuple[str, ...]


def _parse(reply: object) -> PhotoCheck:
    """Raises on anything unexpected; the free-text advice is not passed on."""
    parts = reply["candidates"][0]["content"]["parts"]
    answer = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
    crop, usable, problems = answer["crop"], answer["usable"], answer["problems"]
    if (
        crop not in (*SUPPORTED_GRADE_CROPS, "other")
        or not isinstance(usable, bool)
        or not isinstance(problems, list)
        or any(problem not in PROBLEMS for problem in problems)
    ):
        raise ValueError("unexpected answer")
    problems = tuple(dict.fromkeys(problems))
    return PhotoCheck(crop, usable and "mixed_produce" not in problems, problems)


class GeminiPhotoChecker:
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def check(self, image_bytes: bytes) -> PhotoCheck | None:
        """None means no answer. The farmer's crop choice is never sent."""
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
            image.thumbnail((MAX_SIDE, MAX_SIDE))
            buffer = io.BytesIO()
            # A new RGB image drops EXIF, including any GPS position.
            clean = Image.new("RGB", image.size)
            clean.paste(image)
            clean.save(buffer, "JPEG", quality=95)
            data = base64.b64encode(buffer.getvalue()).decode()
            body = json.dumps(
                {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"inlineData": {"mimeType": "image/jpeg", "data": data}},
                                {"text": PROMPT},
                            ],
                        }
                    ],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "responseSchema": SCHEMA,
                    },
                }
            ).encode()
            request = urllib.request.Request(
                URL,
                body,
                {"Content-Type": "application/json", "x-goog-api-key": self._api_key},
            )
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return _parse(json.load(response))
        except urllib.error.HTTPError as exc:
            logger.warning("Gemini photo check failed: HTTP %s", exc.code)
        except (
            OSError,  # network errors, timeouts and undecodable images
            http.client.HTTPException,
            SyntaxError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            # Type only: messages could repeat request details.
            logger.warning("Gemini photo check failed: %s", type(exc).__name__)
        return None
