"""Validation-only accuracy experiments: keypoints, vocabulary, VLAD, classifiers, RANSAC re-ranking.

Usage: python exp_accuracy.py <cache_dir>   (run from the project root)
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from banknote_recognition.preprocess import find_note_corners, limit_size, read_image
from banknote_recognition.train import load_manifest

CACHE = Path(sys.argv[1])
CACHE.mkdir(parents=True, exist_ok=True)
NFEAT, MAX_SIDE = 1500, 800
rng = np.random.default_rng(0)


def extract(path):
    img = limit_size(read_image(path), MAX_SIDE)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    mask = None
    corners = find_note_corners(img)
    if corners is not None:
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, corners.astype(np.int32), 255)
    kps, desc = cv2.SIFT_create(nfeatures=NFEAT).detectAndCompute(gray, mask)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    order = np.argsort([-k.response for k in kps])
    xy = np.array([kps[i].pt for i in order], np.float32)
    return xy, np.clip(np.round(desc[order]), 0, 255).astype(np.uint8)


def rootsift(d):
    d = d.astype(np.float32)
    d /= d.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(d)


def log(name, acc, extra=""):
    print(f"{name:<58} val acc {acc:.4f}  {extra}", flush=True)


rows = load_manifest(Path("data/splits/manifest.csv"))
y = np.array([r["label"] for r in rows])
idx = {s: np.array([i for i, r in enumerate(rows) if r["split"] == s]) for s in ("train", "val", "test")}
cache_file = CACHE / f"sift_{NFEAT}_{MAX_SIDE}.joblib"
t = time.time()
if cache_file.exists():
    feats = joblib.load(cache_file)
else:
    feats = Parallel(n_jobs=-1, verbose=0)(delayed(extract)(r["path"]) for r in rows)
    joblib.dump(feats, cache_file)
print(f"features ready in {time.time() - t:.0f}s; mean keypoints {np.mean([len(f[1]) for f in feats]):.0f}", flush=True)


def bovw(km, d):
    h = np.bincount(km.predict(d), minlength=km.n_clusters).astype(np.float32) if len(d) else np.zeros(km.n_clusters, np.float32)
    return np.sqrt(h / max(h.sum(), 1))


def vlad(km, d):
    k, dim = km.cluster_centers_.shape
    v = np.zeros((k, dim), np.float32)
    if len(d):
        a = km.predict(d)
        np.add.at(v, a, d - km.cluster_centers_[a])
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12  # intra-normalization
    v = v.ravel()
    v = np.sign(v) * np.sqrt(np.abs(v))  # power normalization
    return v / (np.linalg.norm(v) + 1e-12)


def evaluate(name, X, classifiers):
    for cname, clf in classifiers:
        t0 = time.time()
        clf.fit(X[idx["train"]], y[idx["train"]])
        acc = (clf.predict(X[idx["val"]]) == y[idx["val"]]).mean()
        log(f"{name} | {cname}", acc, f"({time.time() - t0:.0f}s)")


best_global = {}
for n_kp in (500, 1500):
    R = [rootsift(f[1][:n_kp]) for f in feats]
    sample = np.vstack([d[rng.choice(len(d), min(150, len(d)), replace=False)] for d in (R[i] for i in idx["train"]) if len(d)])
    for words in (400, 1500):
        km = MiniBatchKMeans(words, random_state=0, n_init=3, batch_size=8192).fit(sample)
        H = np.array([bovw(km, d) for d in R])
        evaluate(f"BoVW kp={n_kp} words={words}", H, [
            ("RBF SVM + scaler (current)", make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))),
            ("RBF SVM on Hellinger", SVC(C=10, gamma="scale")),
            ("linear SVM", LinearSVC(C=1)),
        ])
    for k in (64, 128):
        km = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=8192).fit(sample)
        V = np.array([vlad(km, d) for d in R])
        evaluate(f"VLAD kp={n_kp} k={k}", V, [
            ("linear SVM C=1", LinearSVC(C=1)),
            ("logistic regression C=10", LogisticRegression(C=10, max_iter=3000)),
        ])
        best_global[(n_kp, k)] = V
    del R

# ---- RANSAC geometric re-ranking on a VLAD shortlist ------------------------------------------
n_kp, k = 1500, 128
V = best_global[(n_kp, k)]
train_ids = idx["train"]


def verify(qi, candidates, n_match):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    dq, xq = rootsift(feats[qi][1][:n_match]), feats[qi][0][:n_match]
    inliers = []
    for ti in candidates:
        dt, xt = rootsift(feats[ti][1][:n_match]), feats[ti][0][:n_match]
        if len(dq) < 2 or len(dt) < 2:
            inliers.append(0)
            continue
        good = [p[0] for p in matcher.knnMatch(dq, dt, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 8:
            inliers.append(0)
            continue
        src = xq[[g.queryIdx for g in good]]
        dst = xt[[g.trainIdx for g in good]]
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
        inliers.append(int(mask.sum()) if mask is not None else 0)
    return inliers


for n_match, K in ((1000, 25),):
    t0 = time.time()
    sims = V[idx["val"]] @ V[train_ids].T
    shortlists = np.argsort(-sims, axis=1)[:, :K]
    all_inliers = Parallel(n_jobs=16, prefer="threads")(
        delayed(verify)(qi, train_ids[sl], n_match) for qi, sl in zip(idx["val"], shortlists))
    elapsed = time.time() - t0
    all_inliers = np.array(all_inliers)
    cand_labels = y[train_ids][shortlists]
    truth = y[idx["val"]]
    for k_use in (10, 25):
        inl, lab = all_inliers[:, :k_use], cand_labels[:, :k_use]
        pred_max = lab[np.arange(len(lab)), inl.argmax(axis=1)]
        votes = []
        for row_inl, row_lab in zip(inl, lab):
            score = defaultdict(int)
            for a, b in zip(row_inl, row_lab):
                score[b] += a
            votes.append(max(score, key=score.get))
        log(f"RANSAC rerank kp={n_match} K={k_use} | max inliers", (pred_max == truth).mean())
        log(f"RANSAC rerank kp={n_match} K={k_use} | summed inliers per class", (np.array(votes) == truth).mean())
    best = all_inliers.max(axis=1)
    pred = cand_labels[np.arange(len(cand_labels)), all_inliers.argmax(axis=1)]
    ok = pred == truth
    print(f"  {elapsed / len(truth) * 16:.2f}s per query single-threaded est.; max inliers correct: "
          f"median {np.median(best[ok]):.0f}, p10 {np.percentile(best[ok], 10):.0f}; "
          f"wrong: median {np.median(best[~ok]) if (~ok).any() else 0:.0f}", flush=True)
    clf = LinearSVC(C=1).fit(V[train_ids], y[train_ids])
    svm_pred = clf.predict(V[idx["val"]])
    for T in (10, 15, 20, 30):
        hybrid = np.where(best >= T, pred, svm_pred)
        log(f"hybrid: RANSAC if max inliers >= {T} else VLAD SVM", (hybrid == truth).mean(),
            f"(RANSAC used for {np.mean(best >= T):.0%})")
    joblib.dump({"inliers": all_inliers, "shortlists": shortlists}, CACHE / "rerank_val.joblib")
