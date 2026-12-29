"""Score Gemini on the supplied phone photos under a protocol written beforehand.

Rules: research/results/gemini-support-2026-12-25/PROTOCOL.md
Needs GEMINI_API_KEY in .env. Answers are saved as they arrive, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import base64
import collections
import csv
import hashlib
import io
import json
import random
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import dotenv_values
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-3.8-flash"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
CROPS = ("wheat", "rice", "mango", "maize")
WATERMARKED = {"mango/C.webp", "rice/C.jpeg"}
REPEATS = 3

CHECK_PROMPT = """You check photos that farmers in Pakistan upload when listing produce for sale.
Describe only what is visible. Name the main produce in the photo. If it is not wheat grain, rice grain,
mango or maize (corn), answer "other". List any problem that would stop a careful person judging its
quality, and give one short, practical instruction for a better photo, or an empty string if none is needed."""

GRAIN = """A: under 5% of visible grains are {trait}
B: 5% to 15%
C: 15% to 30%
D: over 30%"""
RUBRIC = {
    "wheat": GRAIN.format(trait="defective (broken, shrivelled, discoloured, mouldy, insect damaged)"
                          " or foreign matter"),
    "rice": GRAIN.format(trait="broken, discoloured or foreign matter"),
    "maize": GRAIN.format(trait="defective (broken, discoloured, mouldy, insect damaged)"
                          " or foreign matter"),
    "mango": """A: clean, sound skin with at most trivial marks
B: slight blemishes, scarring or uneven colour; fruit sound
C: clear blemishes, bruising or dark spots over a noticeable area
D: rot, mould, leaking or severe deterioration""",
}
GRADE_PROMPT = """Estimate the visible quality grade of the {crop} in this photo.
Grades:
{rubric}
Judge the pictured sample as a whole, from visible evidence only. Do not give a grade a benefit of the doubt.
Always give your best grade, and set gradable to false if the photo does not support a reliable one."""

STRING = {"type": "STRING"}
SCHEMAS = {
    "check": {
        "type": "OBJECT",
        "properties": {
            "crop": {"type": "STRING", "enum": [*CROPS, "other"]},
            "layout": {"type": "STRING", "enum": ["single_item", "few_items", "pile_or_batch", "other"]},
            "problems": {"type": "ARRAY", "items": {"type": "STRING", "enum": [
                "blurry", "too_dark", "too_bright", "too_far", "obstructed", "mixed_produce",
                "watermark_or_graphic", "low_resolution"]}},
            "usable": {"type": "BOOLEAN"},
            "retakeAdvice": STRING,
        },
        "required": ["crop", "layout", "problems", "usable", "retakeAdvice"],
    },
    "grade": {
        "type": "OBJECT",
        "properties": {
            "visibleEvidence": STRING,
            "gradable": {"type": "BOOLEAN"},
            "grade": {"type": "STRING", "enum": list("ABCD")},
        },
        "required": ["visibleEvidence", "gradable", "grade"],
    },
}


def encode(path: Path) -> str:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((1600, 1600))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95)  # no metadata is copied
    return base64.b64encode(buffer.getvalue()).decode()


def valid(task: str, answer: object) -> bool:
    if not isinstance(answer, dict) or any(k not in answer for k in SCHEMAS[task]["required"]):
        return False
    if task == "check":
        return answer["crop"] in (*CROPS, "other") and isinstance(answer["usable"], bool)
    return answer["grade"] in tuple("ABCD") and isinstance(answer["gradable"], bool)


def ask(key: str, image: str, task: str, crop: str) -> dict:
    prompt = CHECK_PROMPT if task == "check" else GRADE_PROMPT.format(crop=crop, rubric=RUBRIC[crop])
    body = json.dumps({
        "contents": [{"role": "user", "parts": [
            {"inlineData": {"mimeType": "image/jpeg", "data": image}}, {"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMAS[task]},
    }).encode()
    errors: list[str] = []
    for attempt in range(4):
        started = time.perf_counter()
        try:
            request = urllib.request.Request(
                URL, body, {"Content-Type": "application/json", "x-goog-api-key": key})
            with urllib.request.urlopen(request, timeout=60) as response:
                reply = json.load(response)
            seconds = round(time.perf_counter() - started, 2)
            parts = reply.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            try:
                answer = json.loads(text)
            except json.JSONDecodeError:
                answer = None
            return {"answer": answer, "valid": valid(task, answer), "seconds": seconds,
                    "errors": errors, "usage": reply.get("usageMetadata"),
                    "servedModel": reply.get("modelVersion")}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace").replace(key, "***")[:500]
            errors.append(f"{exc.code}: {detail}")
            if exc.code != 429 and exc.code < 500:
                raise SystemExit(f"Gemini refused the request: {errors[-1]}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            errors.append(type(exc).__name__)
        if attempt < 3:
            time.sleep(5 * 3**attempt)
    return {"answer": None, "valid": False, "seconds": None, "errors": errors}


def share(rows: list[dict]) -> dict:
    gaps = [abs("ABCD".index(r["grade"]) - "ABCD".index(r["true"])) for r in rows if r["grade"]]
    return {"n": len(rows), "exact": gaps.count(0), "withinOne": sum(g <= 1 for g in gaps),
            "twoOrMoreOff": sum(g >= 2 for g in gaps), "noAnswer": len(rows) - len(gaps)}


def score(output: Path, photos: list[tuple[str, Path]]) -> None:
    calls = [json.loads(line) for line in (output / "raw.jsonl").read_text().splitlines()]
    rows = []
    for name, _ in photos:
        crop, stem = name.split("/")
        mine = {t: [c for c in calls if c["photo"] == name and c["task"] == t] for t in SCHEMAS}
        crops = [c["answer"]["crop"] for c in mine["check"] if c["valid"]]
        top, votes = collections.Counter(crops).most_common(1)[0] if crops else ("", 0)
        grades = sorted(c["answer"]["grade"] for c in mine["grade"] if c["valid"])
        rows.append({
            "photo": name, "crop": crop, "true": stem[0], "seenCrop": top if votes >= 2 else "",
            "usableVotes": sum(c["answer"]["usable"] for c in mine["check"] if c["valid"]),
            "grade": grades[(len(grades) - 1) // 2] if grades else "", "grades": "".join(grades),
            "stable": len(grades) == REPEATS and len(set(grades)) == 1,
            "gradable": sum(c["answer"]["gradable"] for c in mine["grade"] if c["valid"]) >= 2,
        })
    times = sorted(c["seconds"] for c in calls if c["seconds"] is not None)
    p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
    by_crop = {c: share([r for r in rows if r["crop"] == c]) for c in CROPS}
    overall = share(rows)
    crop_ok = sum(r["seenCrop"] == r["crop"] for r in rows)
    maize_ok = sum(r["seenCrop"] == "maize" for r in rows if r["crop"] == "maize")
    grade_pass = overall["exact"] >= 15 and overall["twoOrMoreOff"] <= 1 and not overall["noAnswer"]
    valid_share = sum(c["valid"] for c in calls) / len(calls)
    median = statistics.median(times)
    stable = sum(r["stable"] for r in rows)
    result = {
        "model": MODEL, "calls": len(calls),
        "servedModels": sorted({c.get("servedModel") or "none" for c in calls}),
        "pass": {
            "photoCheck": crop_ok >= 24 and maize_ok == 4, "gradeOverall": grade_pass,
            "gradeByCrop": {c: grade_pass and s["exact"] * 3 >= s["n"] * 2 and not s["twoOrMoreOff"]
                            for c, s in by_crop.items()},
            "stability": stable >= 20,
            "service": valid_share >= 0.98 and median <= 10 and p95 <= 15,
        },
        "cropCorrect": crop_ok, "maizeCorrect": maize_ok, "gradeOverall": overall,
        "gradeByCrop": by_crop, "gradableOnly": share([r for r in rows if r["gradable"]]),
        "withoutWatermarked": share([r for r in rows if r["photo"] not in WATERMARKED]),
        "gradeCounts": collections.Counter(r["grade"] for r in rows), "stablePhotos": stable,
        "usablePhotos": sum(r["usableVotes"] >= 2 for r in rows),
        "validShare": valid_share, "callsWithRetries": sum(bool(c["errors"]) for c in calls),
        "secondsMedian": median, "secondsP95": p95,
        "tokens": {k: sum((c.get("usage") or {}).get(k, 0) for c in calls)
                   for k in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount")},
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Stop after this many new calls.")
    args = parser.parse_args()
    key = (dotenv_values(ROOT / ".env").get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY is missing from .env")
    folder = ROOT / "data/field_test"
    photos = [(f"{c}/{p.name}", p) for c in CROPS for p in sorted((folder / c).iterdir())
              if not p.name.startswith(".")]
    if len(photos) != 25:
        raise SystemExit(f"Expected the 25 protocol photos, found {len(photos)}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "photos-sha256.txt").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {n}\n" for n, p in photos))
    raw = args.output / "raw.jsonl"
    done = {(c["photo"], c["task"], c["repeat"]) for c in
            map(json.loads, raw.read_text().splitlines())} if raw.exists() else set()
    jobs = [(n, p, t, r) for n, p in photos for t in SCHEMAS for r in range(REPEATS)]
    random.Random(0).shuffle(jobs)
    jobs = [j for j in jobs if (j[0], j[2], j[3]) not in done]
    for name, path, task, repeat in jobs[: args.limit]:
        answer = ask(key, encode(path), task, name.split("/")[0])
        if answer["errors"] and not answer["valid"] and answer["seconds"] is None:
            raise SystemExit(f"Stopped, nothing saved for this call: {answer['errors'][-1]}")
        with raw.open("a") as handle:
            handle.write(json.dumps({"photo": name, "task": task, "repeat": repeat, **answer}) + "\n")
        print(name, task, repeat, answer["valid"], answer["seconds"], len(answer["errors"]), flush=True)
    if args.limit is None or len(jobs) <= args.limit:
        score(args.output, photos)


if __name__ == "__main__":
    main()
