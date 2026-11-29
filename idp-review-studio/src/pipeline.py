"""One-call pipeline: image path -> fields + validation + needs_review flag.
Usage: python src/pipeline.py data/images/doc_0000.png
"""
import sys, json, cv2
from preprocess import preprocess
from ocr import run_ocr_data
from extract import extract, validate, field_ocr_conf, combine_confidence

REVIEW_THRESHOLD = 0.85     # fields below this confidence go to the human reviewer

def process(path):
    img = cv2.imread(path)
    text, words = run_ocr_data(preprocess(img))
    fields = extract(text)
    val = validate(fields)
    out = {}
    for k in fields:
        if k not in val: continue
        oc = field_ocr_conf(fields[k], words)
        out[k] = {"value": fields[k], "valid": val[k][0], "ocr_confidence": oc,
                  "confidence": combine_confidence(val[k][0], oc, missing=fields[k] is None)}
    return {"text": text, "fields": out, "needs_review": any(v["confidence"] < REVIEW_THRESHOLD for v in out.values())}

if __name__ == "__main__":
    print(json.dumps(process(sys.argv[1]), indent=2, ensure_ascii=False))
