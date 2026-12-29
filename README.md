# farm2fork-ai

AI-powered crop quality grading pipeline for Farm2Fork.

The grading MVP supports four crops selected explicitly by the farmer:

- wheat
- rice
- mango
- maize
Supported photos receive an optional `A`, `B`, `C`, or `D` model suggestion, confirmed by
the farmer. **Other crop** is a client-side selection that skips quality inference; unsupported
direct requests are rejected. Cotton and sugarcane have no grading training data.

## Current Status

The MVP serving flow and release artifact are documented in [docs/mvp-grading.md](docs/mvp-grading.md).
The research scripts and historical implementation plan remain available.

## Inference service (FastAPI)

The service in `src/crop_grading/service/` is what the Farm2Fork backend calls
(master context 10.2). Only the Nest backend should reach it.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Liveness, and whether a **trained** checkpoint is loaded |
| `POST /predict/quality` | Multipart `image` + `crop` → grade A–D, probabilities, confidence |
| `POST /predict/price` | Product facts → dated official wholesale PKR reference (`method: official_wholesale`) |

**Quality model.** The default is the frozen plain grade-only EfficientNet-B0 seed-42
checkpoint. The farmer supplies the crop. When local CLIP weights are configured with
`CROP_MATCH_WEIGHTS`, the service also checks whether the image shows that crop. The service
also loads legacy crop-conditioned checkpoints to permit gradual rollout/rollback.
Missing or mismatched weights make grading unavailable (503), while prices still work.
Explicit `ALLOW_UNTRAINED_MODEL=true` enables labeled development previews only.
The supplied-photo diagnostic showed poor transfer; suggestions require farmer confirmation
and must not be described as certified assessments or 92.8% field accuracy.

**Photo checks (referral).** Softmax confidence did not separate right from wrong on the
supplied phone photos: the four most confident predictions were all wrong. A grade is
therefore shown only when the photo resembles the training photos *and* confidence is at
least 0.7; otherwise the response sets `needsReview` with a `reviewReason`
(`crop_mismatch`, `unfamiliar_photo`, `low_confidence`, `photo_check_unavailable`) and clients ask for a
retake or a manual grade. Similarity is the mean cosine similarity to the 5 nearest training
images in the backbone embedding; the threshold is the validation 5th percentile (0.6575).
`reference/photo_reference.npz` is built by `scripts/build_photo_reference.py` and is tied
to the exact weights by a state-dict fingerprint; any other checkpoint refers every photo.
The familiarity threshold was fixed on curated validation data. On the curated holdout,
familiarity and confidence alone passed 414/466 images (401 correct). Adding the configured
CLIP crop check passed 209/466 (198 correct), before the backend's grade D rule. On the
25-photo diagnostic, one image passed all checks and its suggested grade was wrong.

## Compare recognition and grading models

Use the ML extras and local weights to compare the frozen grader with crop-specific
EfficientNet-B0 and [DINOv2 Small](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)
linear heads. The script reports grade errors, coverage, crop-match false accepts, and
local one-image CPU timings. It hashes the input artifacts and writes predictions per image.

```bash
python scripts/compare_crop_models.py \
  --checkpoint models/exports/mvp-2026-10-14/best_model.pth \
  --dinov2-weights /path/to/dinov2-small.safetensors \
  --clip-weights /path/to/open_clip_model.safetensors \
  --output /path/to/new-run-directory
```

For new field data, pass `--field-manifest` with the columns
`image_path,crop_label,grade_label,split,lot_id,session_id,rubric_version`.
Assign complete lots and capture sessions to `train`, `val` or `test` before fitting.
Paths can be relative to the manifest. The script checks for exact duplicate images
across splits and fits the adapted heads on public training rows plus `field_train`.
Use a consistent crop-specific rubric, review near-duplicates and reserve genuinely
unseen field lots and sessions for `field_test`. Use `--negative-dir` for separate
out-of-scope recognition images.

For an offline four-crop candidate, `scripts/train_four_crop_candidate.py` fits a
separate head for each of wheat, rice, mango and maize and records independent
diagnostics. The packaged heads retain the grades actually present in training.
Use `scripts/predict_four_crop_candidate.py --bundle DIRECTORY --crop CROP --image PHOTO`
to verify the serialized weights on CPU. This candidate reports review required
pending field validation and has a separate artifact format from the serving checkpoint.

## One-photo white-rice research pilot

The pilot estimates the visible kernel count and broken-grain count in one overhead
photo of spread milled white rice on a plain blue surface. It offers manual review for
photos outside its capture or calibration checks. The pilot has a separate CLI and loopback
API. It has no listing grade output.

Install the ML and API extras, then acquire the labeled public white-rice subset and fit a
CPU calibration. The fetcher reads only the selected ZIP members and verifies their integrity.

```bash
python -m pip install -e '.[ml,api]'
python scripts/fetch_africarice.py --output data/raw/africarice-white
python scripts/benchmark_rice_sample.py \
  --manifest data/raw/africarice-white/manifest.csv \
  --output outputs/rice-pilot
python scripts/rice_sample_pilot.py \
  --calibration outputs/rice-pilot/rice_calibration.json \
  --image data/raw/africarice-white/images/ID_0336DC.png
```

Omit `--image` to start the local service. Open `http://127.0.0.1:8093/docs` to submit
one photo to `POST /pilot/rice/sample`. The benchmark JSON records the held-out archive split,
coverage, count errors and local CPU timings. These public photos use controlled acquisition
and have no physical lot identifiers in the labeled manifest. The measurements describe the
photographed sample by count.

## One-photo buyer visual grading pilot

This local research endpoint accepts one photo and the selected crop (`wheat`, `rice`, `mango`,
or `maize`). It returns the AI-assigned visual grade when the model accepts the photo, along with
its reason and rubric version. A retake response omits the grade. The pilot uses the weights and
calibrations prepared in this FYP workspace. Public benchmark coverage varies by crop and the
pilot has no listing integration. Mango currently has three supported source classes, A–C.

```bash
python -m pip install -e '.[ml,api]'
python scripts/buyer_grade_pilot.py \
  --crop rice --image data/raw/africarice-white/images/ID_0F9661.png
python scripts/buyer_grade_pilot.py --port 8094
```

Send `crop` and `image` as multipart form fields to `POST /pilot/buyer-grade`. The API docs are at
`http://127.0.0.1:8094/docs`. Use `--help` to select alternate artifact paths. See the
[experiment report](../research/buyer-visual-grading-2026-11-21.md) for evidence and reproduction.

Use `--rice-contrast PATH` to compare the fitted white-rice model for plain contrasting surfaces.
It still uses one overhead photo of spread grains. See the [rice benchmark and limitations](../research/rice-contrasting-pilot-2026-11-28.md).

Use `--maize-detector PATH` to try the trained maize instance detector in this local pilot.
It uses the same one-photo input and grade response. Its counting and defect results on new
phone capture dates are in the [maize experiment report](../research/maize-detector-iteration-2026-11-21.md).

**Price reference.** `/predict/price` returns observed, dated AMIS Punjab wholesale mandi
prices, not a model: the farmer's own market when it reported (backend sends the farm
city), otherwise the middle half of fair-quality prices across Punjab markets. Every
response carries the commodity, trading date, market scope and source. Products without an
official commodity, or units that cannot be converted, get 422 instead of a guess.
Refresh the snapshot with `scripts/update_official_prices.py` (writes
`configs/official_prices.json`; core crops walk back to their last day with at least three
reporting markets) and release a new image. Prices are wholesale, not farm-gate.

```bash
pip install -e ".[ml,api,dev]"
uvicorn crop_grading.service.app:app --port 8000
# or
docker build -t farm2fork-ai . && docker run -p 8000:8000 farm2fork-ai
```

| Variable | Default |
| --- | --- |
| `MODEL_CHECKPOINT` | `models/checkpoints/grade_only_four_crops_dedup_15ep/best_model.pth` (Docker: `/app/models/best_model.pth`) |
| `MODEL_CONFIG` | `configs/grade_only_four_crops_dedup_15ep.yaml` |
| `MODEL_TRAINED_CROPS` | `wheat,rice,mango,maize` (drives `cropSupported`) |
| `MANGO_MODEL_DIR` | unset; folder of the separate mango A–C grader ([docs](docs/mango-grader.md)) |
| `GEMINI_PHOTO_CHECK` | `false`; sends photos to Gemini for a crop and usability check, never a grade ([docs](docs/gemini-photo-check.md)) |
| `GEMINI_API_KEY` | unset; required when the check is on |
| `ALLOW_UNTRAINED_MODEL` | `false` |
| `AI_SERVICE_TOKEN` | unset; when set, `/predict/*` requires header `X-Internal-Token` |
| `MAX_IMAGE_BYTES` | `8388608` |

## Setup

Create and activate a Python 3.10+ environment, then install dependencies:

```powershell
pip install -r requirements.txt
```

Validate the scaffold and config:

```powershell
python scripts/validate_setup.py
```

Validate dataset manifests:

```powershell
python scripts/validate_manifests.py --no-file-check --allow-missing
```

Build bootstrap quality manifests from confirmed rice and mango mappings:

```powershell
python scripts/build_bootstrap_quality_manifests.py
```

Smoke test dataset loading:

```powershell
python scripts/smoke_test_dataset.py
```

Smoke test model forward pass:

```powershell
python scripts/smoke_test_model.py
```

Run a tiny training sanity check:

```powershell
python scripts/sanity_train_subset.py
```

Run a small checkpointed training experiment:

```powershell
python scripts/train.py
```

Add `--no-progress` to training or evaluation commands if you want plain logs only.
Training uses grade class weights by default. Use `--class-weights none` to disable them, or `--class-weights both` to weight crop and grade losses.
`best_model.pth` is selected by a combined score by default: crop accuracy, adjacent grade accuracy, and exact grade accuracy.
Use `--sampler balanced` to oversample rare crop-grade groups during training.
Training runs are appended to `outputs/experiments/training_runs.csv`.
Training supports early stopping with `--patience` and `--min-delta`; default patience is 8 epochs.

Evaluate a checkpoint:

```powershell
python scripts/evaluate.py --backbone efficientnet_b0 --checkpoint models/checkpoints/best_model.pth
```

## Project Layout

```text
api/                 FastAPI service code
configs/             Hyperparameters and paths
data/raw/            Original datasets, never modified
data/processed/      Cleaned/split training images
data/metadata/       CSV manifests for train/val/test
models/checkpoints/  Training checkpoints
models/exports/      ONNX/TFLite exports
notebooks/           Exploration and error analysis
scripts/             CLI entry points
src/crop_grading/    Python package
tests/               Automated tests
```
