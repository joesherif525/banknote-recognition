"""Validation accuracy of VLAD + linear SVM with improved note localization (back-projection)."""
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import LinearSVC

from banknote_recognition.preprocess import edge_map, limit_size, order_corners, read_image
from banknote_recognition.train import load_manifest

CACHE = Path(sys.argv[1])
MIN_RECT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
MODE = sys.argv[3] if len(sys.argv) > 3 else "level"   # "level" or "ratio"
RATIO = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
TAG = f"{MIN_RECT}" if MODE == "level" else f"{MIN_RECT}_ratio{RATIO}"
rng = np.random.default_rng(0)


def backprojection_quad(image, band=0.06, work_side=320, bins=(8, 16, 16), level=0.03, min_rect=MIN_RECT):
    small = limit_size(image, work_side)
    h, w = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    b = max(2, int(band * min(h, w)))
    border = np.zeros((h, w), np.uint8)
    border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = 255
    idx = [(lab[..., c].astype(np.int32) * n) // 256 for c, n in enumerate(bins)]
    flat = (idx[0] * bins[1] + idx[1]) * bins[2] + idx[2]
    n_bins = int(np.prod(bins))
    hist = np.bincount(flat[border > 0], minlength=n_bins).astype(np.float32)
    if MODE == "ratio":
        # Background colours are over-represented in the border compared with the whole image.
        everywhere = np.bincount(flat.ravel(), minlength=n_bins).astype(np.float32)
        ratio = (hist / hist.sum()) / (everywhere / everywhere.sum() + 1e-9)
        fg = (cv2.blur(ratio[flat].astype(np.float32), (7, 7)) < RATIO).astype(np.uint8) * 255
    else:
        prob = cv2.blur((hist / hist.max())[flat], (7, 7))
        fg = (prob < level).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    rect = cv2.minAreaRect(contour)
    rect_area = rect[1][0] * rect[1][1]
    if not (0.08 <= area / (h * w) <= 0.92) or rect_area == 0 or area / rect_area < min_rect:
        return None
    return order_corners(cv2.boxPoints(rect) * (image.shape[1] / w))


def canny_quad(image, strict):
    area_img = image.shape[0] * image.shape[1]
    contours, _ = cv2.findContours(edge_map(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if area < 0.15 * area_img:
            break
        if area > 0.95 * area_img:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx), "canny-quad"
        if strict:
            return None, None
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        if cv2.contourArea(box) <= 0.85 * area_img:
            return order_corners(box), "canny-box"
        return None, None
    return None, None


def locate(image):
    quad, how = canny_quad(image, strict=True)
    if quad is not None:
        return quad, how
    quad = backprojection_quad(image)
    if quad is not None:
        return quad, "backprojection"
    return canny_quad(image, strict=False)


def extract(path):
    img = limit_size(read_image(path), 800)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    quad, how = locate(img)
    mask = None
    if quad is not None:
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    kps, desc = cv2.SIFT_create(nfeatures=1500).detectAndCompute(gray, mask)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8), how
    order = np.argsort([-k.response for k in kps])
    return (np.array([kps[i].pt for i in order], np.float32),
            np.clip(np.round(desc[order]), 0, 255).astype(np.uint8), how)


def rootsift(d):
    d = d.astype(np.float32)
    d /= d.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(d)


def vlad(km, d):
    k, dim = km.cluster_centers_.shape
    v = np.zeros((k, dim), np.float32)
    if len(d):
        a = km.predict(d)
        np.add.at(v, a, d - km.cluster_centers_[a])
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    v = v.ravel()
    v = np.sign(v) * np.sqrt(np.abs(v))
    return v / (np.linalg.norm(v) + 1e-12)


rows = load_manifest(Path("data/splits/manifest.csv"))
y = np.array([r["label"] for r in rows])
idx = {s: np.array([i for i, r in enumerate(rows) if r["split"] == s]) for s in ("train", "val")}
t = time.time()
cache_file = CACHE / f"sift_seg_{TAG}.joblib"
if cache_file.exists():
    feats = joblib.load(cache_file)
else:
    feats = Parallel(n_jobs=-1)(delayed(extract)(r["path"]) for r in rows)
    joblib.dump(feats, cache_file)
how = np.array([str(f[2]) for f in feats])
print(f"extracted in {time.time() - t:.0f}s; localization used:",
      {k: int(v) for k, v in zip(*np.unique(how, return_counts=True))}, flush=True)
R = [rootsift(f[1]) for f in feats]
sample = np.vstack([R[i][rng.choice(len(R[i]), min(150, len(R[i])), replace=False)] for i in idx["train"] if len(R[i])])
km = MiniBatchKMeans(128, random_state=0, n_init=3, batch_size=8192).fit(sample)
V = np.array([vlad(km, d) for d in R])
joblib.dump(V, CACHE / f"vlad_seg_{TAG}.joblib")
pred = LinearSVC(C=1).fit(V[idx["train"]], y[idx["train"]]).predict(V[idx["val"]])
ok = pred == y[idx["val"]]
print(f"{TAG}: VLAD + linear SVM val acc {ok.mean():.4f}")
for k in np.unique(how[idx["val"]]):
    m = how[idx["val"]] == k
    print(f"  localized by {k:<15} n={m.sum():>3} acc {ok[m].mean():.3f}")
