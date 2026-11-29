"""OCR wrapper + error metrics. Works on Windows (default Tesseract install), Linux and Docker."""
import os, pytesseract

_WIN = r"C:\Program Files\Tesseract-OCR"
if os.name == "nt" and os.path.exists(_WIN):
    pytesseract.pytesseract.tesseract_cmd = os.path.join(_WIN, "tesseract.exe")
    os.environ.setdefault("TESSDATA_PREFIX", os.path.join(_WIN, "tessdata"))
else:
    os.environ.setdefault("TESSDATA_PREFIX", os.path.expanduser("~/tessdata"))   # Docker sets this itself

def run_ocr(gray, lang="ben+eng", psm=6):
    try:
        return pytesseract.image_to_string(gray, lang=lang, config=f"--psm {psm}", timeout=20).strip()
    except RuntimeError:      # Tesseract took too long (usually a very noisy image)
        return ""

def run_ocr_data(gray, lang="ben+eng", psm=6):
    """Like run_ocr, but also returns every recognised word with Tesseract's confidence (0-100)."""
    try:
        d = pytesseract.image_to_data(gray, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT, timeout=20)
    except RuntimeError:
        return "", []
    words, lines = [], {}
    for i, t in enumerate(d["text"]):
        if not str(t).strip(): continue
        c = float(d["conf"][i])
        if c < 0: continue
        words.append({"text": t, "conf": c})
        lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(t)
    return "\n".join(" ".join(v) for v in lines.values()), words

def _edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def cer(ref, hyp):
    ref, hyp = " ".join(ref.split()), " ".join(hyp.split())
    return _edit(ref, hyp) / max(1, len(ref))

def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    return _edit(r, h) / max(1, len(r))
