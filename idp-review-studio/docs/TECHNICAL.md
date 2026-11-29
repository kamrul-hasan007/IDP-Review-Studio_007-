# Technical Notes

## Overview
Six stages: image preprocessing, OCR, field extraction, validation with confidence scores, human review, and
storage with analytics. All processing runs locally in Python; no document is sent to an external service.

## Modules
| File | Purpose |
|---|---|
| `src/generate_data.py` | Synthetic English and Bangla forms with rotation, blur, noise and uneven lighting, plus label files |
| `src/preprocess.py` | Illumination correction, deskew (projection profile, +-8 degrees), non-local-means denoising (h=25), CLAHE (clip 2.0, 8x8), Gaussian blur + Otsu |
| `src/ocr.py` | Tesseract wrapper (`ben+eng`, page mode 6, 20 s timeout), word confidences, CER and WER |
| `src/extract.py` | Regular-expression extraction, validation, OCR-based confidence |
| `src/pipeline.py` | Runs the pipeline on one image; `REVIEW_THRESHOLD = 0.85` |
| `src/evaluate.py`, `review_rate.py`, `confidence_eval.py`, `compare_ocr.py` | Evaluation scripts |
| `src/review_app.py` | Streamlit dashboard |
| `src/api.py` | FastAPI service with SQLAlchemy |

## Extraction and validation
- Bangla digits are converted to English digits first.
- Mobile: `01[3-9]` + 8 digits (optional `+88`); date: day/month/year; email; NID: 10, 13 or 17 digits (phone numbers
  are removed first); amount: after `BDT`, `Tk` or the taka sign; name: text after the label `Name`.
- Validation: phone format, NID length, email format, date of birth year 1930-2012, amount greater than zero.
- Confidence: failed format 0.30, missing 0.0, valid field = lowest Tesseract word confidence of its words (max 0.99).
- A document needs review if any field is below the threshold.

## Data model
| Table | Columns |
|---|---|
| `reviews` (dashboard, `idp_reviews.db`) | doc (PK), reviewer, status, reviewed_at, seconds, needed_review, corrections, fields_json |
| `documents` (API) | id, original_name, stored_name, uploaded_at, status, needs_review, seconds, raw_text, fields_json |
| `audit_log` (API) | id, doc_id, action, actor, at |

## REST API
| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/documents` | Upload a PNG or JPG (max 10 MB) |
| GET | `/documents` | List documents (optional `status`) |
| GET | `/documents/{id}` | Fields with confidence |
| PUT | `/documents/{id}/fields` | Submit corrections (confidence becomes 1.0) |
| POST | `/documents/{id}/approve` | Approve a record |
| GET | `/export?format=json\|csv` | Export approved records |
| GET | `/analytics/summary` | Dashboard indicators |
| GET | `/health` | Health check |

Uploads are validated (file type, size, readable image) and stored under random names. The optional `X-User`
header is written to the audit log.

## Docker
`docker-compose.yml` starts `db` (PostgreSQL 16 with health check and volume), `api` (port 8000, uses
`IDP_DATABASE_URL`) and `dashboard` (port 8501; `./data` and `./db` are mounted).

## Testing
`pytest -q tests` runs four tests: health check, rejection of non-image files, rejection of fake images, and
the full upload - correct - approve - export - analytics cycle.

## Known limitations and future work
See the README (Limitations and Roadmap).
