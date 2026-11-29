# Reviewer User Guide (IDP Review Studio)

## Purpose
IDP Review Studio is the screen where a person checks the data that the system has read from a scanned
document. Fields the system is not sure about are marked so the reviewer can correct them before the record
is approved.

## Starting the application
1. Open the project folder in a terminal and activate the virtual environment.
2. First time only, create sample documents: `python src/generate_data.py --n 100 --out data`
3. Start the app: `streamlit run src/review_app.py` (opens at http://localhost:8501)
4. Stop it with `Ctrl+C`.

With Docker instead: `docker compose up --build`, then open http://localhost:8501 (dashboard) and
http://localhost:8000/docs (API). Stop with `docker compose down`.

## The screen
| Part | What it does |
|---|---|
| Reviewer name | Saved with every review |
| Review threshold | Fields with confidence below this value are sent to review (default 0.85) |
| Show documents | Filter: All, Pending, Needs review, Approved, Rejected |
| Demo mode | Compares each field with the correct answer (synthetic sample documents only) |
| Progress bar | How many documents were approved or rejected |
| Tabs | Review, Analytics, Upload, Export |

## Reviewing a document
1. Choose a document from the list or use Previous / Next.
2. Look at the scan on the left. The tab *After preprocessing* shows the cleaned image used for reading.
3. Check the fields on the right. Each has a coloured badge:

| Badge | Meaning | Action |
|---|---|---|
| OK (green) | Confidence 95% or more and the format is valid | Quick look |
| UNSURE (amber) | Confidence above the threshold but below 95% | Check the value |
| CHECK (red) | Confidence below the threshold, or the field is empty / has a wrong format | Check and correct |

4. Correct wrong values by typing. *Raw OCR text* shows exactly what was read.
5. Press **Approve** to save, or **Reject** if the document cannot be used. The next document opens.

## Other tabs
- **Analytics**: approved / rejected / pending counts, fields corrected most often, average review time.
  *Process all documents for statistics* adds charts of flagged fields and the confidence distribution.
- **Upload**: add PNG or JPG scans; they are processed and added to the list.
- **Export**: approved records as CSV or JSON.

## Where results are saved
Every approved or rejected document is saved in `idp_reviews.db` (SQLite) with the reviewer name, time,
seconds spent and the corrected fields. Delete the file to reset progress.

## Common problems
| Problem | Solution |
|---|---|
| No images found in data/images | Run the generate_data command above |
| `streamlit` is not recognized | Activate the environment and run `pip install -r requirements.txt` |
| Bangla text is not read | Install the Bengali language data for Tesseract |
| Page looks old after a change | Press `R` in the browser |
