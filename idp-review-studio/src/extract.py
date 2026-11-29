"""Step 5: rule-based field extraction + Step 6: validation & confidence."""
import re
BN2EN = str.maketrans("\u09e6\u09e7\u09e8\u09e9\u09ea\u09eb\u09ec\u09ed\u09ee\u09ef", "0123456789")

PATTERNS = {
    "phone":  r"(?:\+?88)?(01[3-9]\d{8})",
    "dob":    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{4})\b",
    "email":  r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "nid":    r"(?<!\d)(\d{17}|\d{13}|\d{10})(?!\d)",
    "amount": r"(?:BDT|Tk\.?|\u09f3)\s*([\d,]+(?:\.\d+)?)",
}

def extract(text):
    t = text.translate(BN2EN); out = {}
    for k, p in PATTERNS.items():
        if k == "nid":  # avoid matching the phone number
            t_nophone = re.sub(PATTERNS["phone"], " ", t)
            m = re.search(p, t_nophone)
        else:
            m = re.search(p, t)
        out[k] = (m.group(1) if m and m.groups() else (m.group(0) if m else None))
    m = re.search(r"Name\s*[:\-]\s*(.+)", text); out["name_en"] = m.group(1).strip() if m else None
    return out

def validate(fields):
    """Return {field: (is_valid, confidence 0-1)} using format rules."""
    from datetime import datetime
    res = {}
    for k, v in fields.items():
        if v is None: res[k] = (False, 0.0); continue
        ok = True
        if k == "phone": ok = bool(re.fullmatch(r"01[3-9]\d{8}", v))
        elif k == "nid": ok = len(v) in (10, 13, 17)
        elif k == "email": ok = bool(re.fullmatch(r"[\w.+-]+@[\w-]+\.[\w.-]+", v))
        elif k == "dob":
            try: d = datetime.strptime(re.sub(r"[-.]", "/", v), "%d/%m/%Y"); ok = 1930 <= d.year <= 2012
            except ValueError: ok = False
        elif k == "amount": ok = float(v.replace(",", "")) > 0
        res[k] = (ok, 0.95 if ok else 0.30)
    return res


# ---------------------------------------------------------------- OCR-based confidence (Week 9)
def _norm(t):
    return re.sub(r"[^\w@./,-]", "", t.translate(BN2EN))

def field_ocr_conf(value, words):
    """Lowest Tesseract word confidence (0-1) among the words that make up this field, or None if no word matches."""
    if not value: return None
    v = _norm(value); confs = []
    for w in words:
        t = _norm(w["text"])
        if len(t) >= 2 and (t in v or v in t): confs.append(w["conf"])
    return min(confs) / 100 if confs else None

def combine_confidence(valid, ocr_conf, missing=False):
    """Final field confidence: format check first, then how sure the OCR engine was about the characters."""
    if missing: return 0.0
    if not valid: return 0.30
    return round(min(0.99, ocr_conf), 2) if ocr_conf is not None else 0.50
