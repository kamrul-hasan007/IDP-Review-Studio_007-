"""Steps 3-6 together: compare raw vs preprocessed OCR and score field extraction.
Usage: python src/evaluate.py --data data --limit 30
"""
import argparse, glob, json, time, cv2, pandas as pd
from preprocess import preprocess
from ocr import run_ocr, cer, wer
from extract import extract, validate

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--limit", type=int, default=30)
a = ap.parse_args()
rows, hits = [], {k: [0, 0] for k in ["phone", "dob", "email", "nid", "amount", "name_en"]}
for lp in sorted(glob.glob(f"{a.data}/labels/*.json"))[: a.limit]:
    lab = json.load(open(lp, encoding="utf-8")); img = cv2.imread(lp.replace("labels", "images").replace(".json", ".png"))
    t0 = time.time(); raw = run_ocr(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)); t_raw = time.time() - t0
    t0 = time.time(); pre = run_ocr(preprocess(img)); t_pre = time.time() - t0
    ref = lab["text"]; f = extract(pre)
    for k in hits:
        hits[k][1] += 1; hits[k][0] += int((f.get(k) or "").replace(",", "") == lab["fields"][k].replace(",", ""))
    print(lp, round(time.time()-t0,1), flush=True)
    rows.append(dict(cer_raw=cer(ref, raw), cer_pre=cer(ref, pre), wer_raw=wer(ref, raw), wer_pre=wer(ref, pre), sec_raw=t_raw, sec_pre=t_pre))
df = pd.DataFrame(rows); print(df.mean().round(4).to_string())
print("\nField accuracy (exact match, preprocessed pipeline):")
for k, (c, n) in hits.items(): print(f"  {k:8s} {c}/{n} = {c/n:.2%}")
df.to_csv("results_ocr.csv", index=False)
