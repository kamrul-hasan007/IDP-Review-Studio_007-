"""Step 2: generate synthetic application forms (English + Bangla) with ground-truth labels.
Usage: python src/generate_data.py --n 200 --out data
"""
import argparse, json, random, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_BN = os.path.join(ROOT, "fonts", "NotoSansBengali-Regular.ttf")
FONT_BN_URL = "https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSansBengali/hinted/ttf/NotoSansBengali-Regular.ttf"
_EN_CANDIDATES = ["C:/Windows/Fonts/times.ttf", "/Library/Fonts/Times New Roman.ttf",
                  "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                  "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]

def _fonts(size=44):
    """English font from the system; the Bangla font (Noto Sans Bengali, SIL OFL) is downloaded on first use."""
    if not os.path.exists(FONT_BN):
        import urllib.request
        os.makedirs(os.path.dirname(FONT_BN), exist_ok=True)
        print("Downloading Noto Sans Bengali font (first run only)...")
        urllib.request.urlretrieve(FONT_BN_URL, FONT_BN)
    en = next((p for p in _EN_CANDIDATES if os.path.exists(p)), None)
    fe = ImageFont.truetype(en, size) if en else ImageFont.load_default(size=size)
    return fe, ImageFont.truetype(FONT_BN, size)

NAMES = [("Md. Rahim Uddin", "\u09ae\u09cb\u0983 \u09b0\u09b9\u09bf\u09ae \u0989\u09a6\u09cd\u09a6\u09bf\u09a8"),
         ("Fatema Akter", "\u09ab\u09be\u09a4\u09bf\u09ae\u09be \u0986\u0995\u09cd\u09a4\u09be\u09b0"),
         ("Abdul Karim", "\u0986\u09ac\u09a6\u09c1\u09b2 \u0995\u09b0\u09bf\u09ae"),
         ("Nusrat Jahan", "\u09a8\u09c1\u09b8\u09b0\u09be\u09a4 \u099c\u09be\u09b9\u09be\u09a8"),
         ("Sabbir Hossain", "\u09b8\u09be\u09ac\u09cd\u09ac\u09bf\u09b0 \u09b9\u09cb\u09b8\u09c7\u09a8"),
         ("Tasnim Sultana", "\u09a4\u09be\u09b8\u09a8\u09bf\u09ae \u09b8\u09c1\u09b2\u09a4\u09be\u09a8\u09be"),
         ("Mizanur Rahman", "\u09ae\u09bf\u099c\u09be\u09a8\u09c1\u09b0 \u09b0\u09b9\u09ae\u09be\u09a8"),
         ("Shirin Begum", "\u09b6\u09bf\u09b0\u09bf\u09a8 \u09ac\u09c7\u0997\u09ae")]
BN_LABEL = "\u09a8\u09be\u09ae"  # "Name" in Bangla

def make_record(rng):
    en, bn = rng.choice(NAMES)
    return {
        "name_en": en, "name_bn": bn,
        "dob": f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(1975,2005)}",
        "phone": "01" + str(rng.randint(3, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(8)),
        "nid": "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([10, 13, 17]))),
        "email": en.lower().replace(" ", "").replace(".", "") + str(rng.randint(1, 99)) + "@example.com",
        "amount": f"{rng.randint(500, 99000):,}",
    }

def lines_of(r):
    return ["APPLICATION FORM", f"Name: {r['name_en']}", f"{BN_LABEL}: {r['name_bn']}",
            f"Date of Birth: {r['dob']}", f"Mobile: {r['phone']}", f"NID: {r['nid']}",
            f"Email: {r['email']}", f"Amount: BDT {r['amount']}"]

def render(lines):
    img = Image.new("L", (1240, 1000), 255)
    d = ImageDraw.Draw(img)
    fe, fb = _fonts()
    y = 80
    for i, ln in enumerate(lines):
        if i == 2:   # Bangla line: Noto Bengali has no ':' glyph, so draw label / colon / value separately
            label, value = ln.split(": ", 1)
            d.text((100, y), label, font=fb, fill=0)
            x = 100 + d.textlength(label, font=fb)
            d.text((x, y), ":", font=fe, fill=0)
            d.text((x + 22, y), value, font=fb, fill=0)
        else:
            d.text((100, y), ln, font=fe, fill=0)
        y += 105
    return np.array(img)

def degrade(a, rng):
    h, w = a.shape
    ang = rng.uniform(-6, 6)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    a = cv2.warpAffine(a, M, (w, h), borderValue=255)
    # uneven lighting / shadow
    grad = np.tile(np.linspace(rng.uniform(0.45, 0.9), 1.0, w), (h, 1))
    a = (a * grad).astype(np.uint8)
    a = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.6, 1.8))
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(8, 28), a.shape)
    return np.clip(a + noise, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42); args = ap.parse_args()
    rng = random.Random(args.seed); os.makedirs(f"{args.out}/images", exist_ok=True); os.makedirs(f"{args.out}/labels", exist_ok=True)
    for i in range(args.n):
        r = make_record(rng); ls = lines_of(r)
        clean = render(ls); noisy = degrade(clean, rng)
        cv2.imwrite(f"{args.out}/images/doc_{i:04d}.png", noisy)
        json.dump({"fields": r, "lines": ls, "text": "\n".join(ls)}, open(f"{args.out}/labels/doc_{i:04d}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Generated {args.n} documents in {args.out}/")
