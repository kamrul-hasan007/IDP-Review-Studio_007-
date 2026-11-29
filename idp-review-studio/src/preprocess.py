"""Step 3: image preprocessing (grayscale -> deskew -> denoise -> contrast -> adaptive threshold)."""
import cv2, numpy as np

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

def estimate_skew(gray, max_angle=8.0, step=0.5):
    """Projection-profile method: the correct angle gives the sharpest text-line peaks."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)          # suppress scanner noise before thresholding
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    h, w = bw.shape; best, best_s = 0.0, -1.0
    for ang in np.arange(-max_angle, max_angle + step, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        r = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST)
        s = np.var(r.sum(axis=1).astype(np.float64))
        if s > best_s: best, best_s = ang, s
    return best          # rotate the image by this angle to straighten it

def deskew(gray):
    ang = estimate_skew(gray)
    if abs(ang) < 0.2: return gray, 0.0
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255), ang

def normalize_illumination(gray):
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), 51)   # estimate background
    return cv2.normalize(255 - cv2.absdiff(gray, bg), None, 0, 255, cv2.NORM_MINMAX)

def preprocess(img, binarize=True):
    g = to_gray(img)
    g = normalize_illumination(g)
    g, ang = deskew(g)
    g = cv2.fastNlMeansDenoising(g, None, h=25)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    if binarize:
        g = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return g
