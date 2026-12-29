# Optional mango A–C grader

Off by default. Setting `MANGO_MODEL_DIR` makes mango photos use a separate model; wheat, rice and
maize are unaffected. Leave it unset, or empty, and restart to go back.

## What it does

1. Isolates one mango from a plain, pale surface. Anything else (piles, boxes, patterned cloth, dark
   surfaces) returns `needsReview: true` with `unfamiliar_photo`.
2. Averages three fine-tuned DINOv2 Small models over four flips. Below 0.75 confidence it returns
   `low_confidence`.
3. Returns A, B or C. It never returns D; `probabilities.D` is 0.

The API is unchanged apart from `mangoModelVersion` in `/health`. `photoSimilarity` still comes from
the general model and is informational for mango; the backend refuses grades without it. If the photo
reference is missing, mango grades are referred too. The CLIP crop check still applies when enabled.

## Evidence (22 December 2026)

| Test | Result |
| --- | --- |
| Multan test photos | 71/80 graded, all 71 correct; shares a capture date with training photos |
| Kaggle freshness photos | 57/178 graded, below the 50% pass mark; 0/78 rotten shown A or B |
| Supplied pile and box photos | 6/6 referred; the check was tuned on these |

**It missed a release pass mark and is for guided demos only:** one mango on white paper. Accuracy
on Pakistani farmers' phone photos is unmeasured. Fresh fruit can be graded too low.

## Use

```bash
python scripts/export_mango_model.py --weights PATH/TO/SEEDS --floor 0.75 --output models/exports/mango-NEW
```

```bash
MANGO_MODEL_DIR=models/exports/mango-2026-12-22 uvicorn crop_grading.service.app:app --app-dir src --port 8000
```

Weights stay out of git and the image; mount the folder. Startup checks every file against
`manifest.json`. A configured but invalid folder makes all grading unavailable (503), as with
`CROP_MATCH_WEIGHTS`; prices keep working.

On the development Mac, one CPU thread: median 0.38 s per photo. Service memory was 1,126 MB after 87
full-size photos, against 462 MB at idle with the setting off. Check the server has room first.
