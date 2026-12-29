# Optional Gemini photo check

Off by default. When on, each photo sent for grading goes to Google's `gemini-3.8-flash` first, which says which crop it
shows and whether it is usable. **It never grades:** Gemini failed our grading test (6/25 exact).

## Turn it on

```bash
GEMINI_PHOTO_CHECK=true uvicorn crop_grading.service.app:app --app-dir src --port 8000 --env-file .env
```

`GEMINI_API_KEY` must be in the environment; the service does not read `.env` by itself. A key alone does not turn the check
on, and turning it on without a key stops the service at startup. Set `GEMINI_PHOTO_CHECK=false` and restart to go back.

## What it does

| Gemini says | Result |
| --- | --- |
| A different crop, or not a supported crop | `needsReview`, `crop_mismatch` |
| Unusable, or mixed produce | `needsReview`, `unfamiliar_photo`, with codes in `photoProblems` |
| Right crop, usable | The local similarity and confidence checks still decide |
| No valid answer within 12 s, or any error | The local CLIP check runs if `CROP_MATCH_WEIGHTS` is set; otherwise no crop check |

Set `CROP_MATCH_WEIGHTS` as well, or there is nothing to fall back to. `cropCheckedBy` in the response says which check ran,
and `/health` reports `geminiPhotoCheck`. Failures are logged by type only, never with the key. An untrained model sends nothing.
The backend passes
`detectedCrop` and `photoProblems` to the apps, which show them as fixed English and Urdu messages.

## Privacy

Photos leave our server. They are re-encoded without metadata such as location; the farmer's name, crop choice and file name
are not sent. Use a paid key: on the free tier Google may use the photos to improve its products. Tell farmers before a public launch.

## Evidence (25 December 2026)

| Check through the running service | CLIP only | Gemini |
| --- | --- | --- |
| Supplied photos accepted as the right crop | 20/25 | 25/25 |
| Maize accepted | 0/4 | 4/4 |
| Non-crop and mixed pictures refused as a crop mismatch | 29/32 | 32/32, one by the CLIP fallback |
| Response time, median / 95th percentile / longest | 0.08 / 0.10 / 0.56 s | 5.3 / 8.7 / 12.2 s |
| Supplied photos that end with a grade | 1/25 | 1/25 |

**It does not make more photos gradable.** The local model still refers the rest. Similar real produce such as barley or
lentils was not tested. The prompt is the tested one, so retest after changing it or the model.
