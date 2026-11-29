"""Week 9: compare the old confidence (format check only) with the new one (format check + OCR word confidence).
Usage: python src/confidence_eval.py --data data --limit 100
"""
import argparse, glob, json, cv2
from preprocess import preprocess
from ocr import run_ocr_data
from extract import extract, validate, field_ocr_conf, combine_confidence

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--limit", type=int, default=100)
a = ap.parse_args()
KEYS = ["phone", "dob", "email", "nid", "amount", "name_en"]
rows = []                                    # one row per field: (doc, old_conf, new_conf, is_wrong)
for n, lp in enumerate(sorted(glob.glob(f"{a.data}/labels/*.json"))[: a.limit], 1):
    truth = json.load(open(lp, encoding="utf-8"))["fields"]
    text, words = run_ocr_data(preprocess(cv2.imread(lp.replace("labels", "images").replace(".json", ".png"))))
    f = extract(text); v = validate(f)
    for k in KEYS:
        old = v[k][1]; new = combine_confidence(v[k][0], field_ocr_conf(f[k], words), missing=f[k] is None)
        wrong = (f[k] or "").replace(",", "") != truth[k].replace(",", "")
        rows.append((n, old, new, wrong))
    print(n, end=" ", flush=True)
total, wrong_total, docs = len(rows), sum(r[3] for r in rows), len(rows) // len(KEYS)
def report(name, idx, thr):
    flagged = [r for r in rows if r[idx] < thr]; caught = sum(r[3] for r in flagged)
    docs_f = len({r[0] for r in flagged})
    prec = caught / len(flagged) if flagged else 0
    print(f"{name:28s} {len(flagged):4d} ({len(flagged)/total:5.1%})  docs {docs_f:3d} ({docs_f/docs:5.1%})  "
          f"wrong caught {caught:3d}/{wrong_total} ({caught/max(wrong_total,1):5.1%})  precision {prec:5.1%}")
print(f"\n\nFields: {total}, wrong fields: {wrong_total} ({wrong_total/total:.1%})\n")
print("Method / threshold            fields flagged   documents flagged   wrong fields caught        precision")
report("OLD (format only) 0.60", 1, 0.60)
for t in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95): report(f"NEW (+OCR confidence) {t:.2f}", 2, t)
