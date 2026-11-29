"""Week 6: compare Tesseract and EasyOCR (raw vs preprocessed). Needs:  pip install easyocr
Usage: python src/compare_ocr.py --data data --limit 30      (EasyOCR downloads its Bangla model on first run)
"""
import argparse, glob, json, time, cv2, pandas as pd
from preprocess import preprocess, to_gray
from ocr import run_ocr, cer, wer

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--limit", type=int, default=30)
a = ap.parse_args()

import easyocr
reader = easyocr.Reader(["bn", "en"], gpu=False)

def easy_text(img):
    """Run EasyOCR and rebuild text lines (it returns separate boxes)."""
    boxes = reader.readtext(img, detail=1, paragraph=False)
    items = sorted(((sum(p[1] for p in b[0]) / 4, b[0][0][0], b[1]) for b in boxes))   # (y_center, x_left, text)
    lines, cur, last_y = [], [], None
    for y, x, t in items:
        if last_y is not None and abs(y - last_y) > 30: lines.append(sorted(cur)); cur = []
        cur.append((x, t)); last_y = y
    if cur: lines.append(sorted(cur))
    return "\n".join(" ".join(t for _, t in ln) for ln in lines)

methods = {
    "tesseract_raw":   lambda img: run_ocr(to_gray(img)),
    "tesseract_pre":   lambda img: run_ocr(preprocess(img)),
    "easyocr_raw":     lambda img: easy_text(to_gray(img)),
    "easyocr_pre":     lambda img: easy_text(preprocess(img, binarize=False)),
}
rows = []
for lp in sorted(glob.glob(f"{a.data}/labels/*.json"))[: a.limit]:
    ref = json.load(open(lp, encoding="utf-8"))["text"]
    img = cv2.imread(lp.replace("labels", "images").replace(".json", ".png"))
    row = {}
    for name, fn in methods.items():
        t0 = time.time(); out = fn(img); row[f"{name}_cer"] = cer(ref, out); row[f"{name}_wer"] = wer(ref, out); row[f"{name}_sec"] = time.time() - t0
    rows.append(row); print(len(rows), end=" ", flush=True)
df = pd.DataFrame(rows).mean()
print("\n\nMethod            CER      WER      sec/page")
for n in methods: print(f"{n:16s} {df[n+'_cer']:7.2%} {df[n+'_wer']:8.2%} {df[n+'_sec']:8.2f}")
pd.DataFrame(rows).to_csv("results_compare_ocr.csv", index=False)
