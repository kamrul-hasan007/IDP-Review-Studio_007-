"""Measure how many fields the system sends to human review (for report Table 2.3).
Usage: python src/review_rate.py --data data --limit 100
"""
import argparse, glob, json, cv2
from pipeline import process, REVIEW_THRESHOLD

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--limit", type=int, default=100)
a = ap.parse_args()
KEYS = ["phone", "dob", "email", "nid", "amount", "name_en"]
docs = fields = flagged = wrong = wrong_flagged = docs_flagged = 0
for lp in sorted(glob.glob(f"{a.data}/labels/*.json"))[: a.limit]:
    truth = json.load(open(lp, encoding="utf-8"))["fields"]
    res = process(lp.replace("labels", "images").replace(".json", ".png"))
    docs += 1; docs_flagged += int(res["needs_review"])
    for k in KEYS:
        f = res["fields"][k]; fields += 1
        is_flagged = f["confidence"] < REVIEW_THRESHOLD
        is_wrong = (f["value"] or "").replace(",", "") != truth[k].replace(",", "")
        flagged += is_flagged; wrong += is_wrong; wrong_flagged += (is_flagged and is_wrong)
    print(docs, end=" ", flush=True)
print(f"\n\nDocuments processed        : {docs}")
print(f"Documents needing review   : {docs_flagged} ({docs_flagged/docs:.1%})")
print(f"Fields sent to review      : {flagged}/{fields} ({flagged/fields:.1%})")
print(f"Wrong fields (vs truth)    : {wrong}/{fields} ({wrong/fields:.1%})")
print(f"Wrong fields caught        : {wrong_flagged}/{max(wrong,1)} ({wrong_flagged/max(wrong,1):.1%})")
