"""Contact sheet of validation errors (VLAD + linear SVM) with the detected outline, if any."""
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC

from banknote_recognition.preprocess import find_note_corners, limit_size, read_image
from banknote_recognition.train import load_manifest

CACHE, OUT = Path(sys.argv[1]), sys.argv[2]
rows = load_manifest(Path("data/splits/manifest.csv"))
y = np.array([r["label"] for r in rows])
idx = {s: np.array([i for i, r in enumerate(rows) if r["split"] == s]) for s in ("train", "val")}
V = joblib.load(CACHE / "vlad_1500_128.joblib")
pred = LinearSVC(C=1).fit(V[idx["train"]], y[idx["train"]]).predict(V[idx["val"]])
wrong = idx["val"][pred != y[idx["val"]]]
rng = np.random.default_rng(1)
pick = rng.choice(wrong, min(40, len(wrong)), replace=False)
tiles = []
for i in pick:
    img = limit_size(read_image(rows[i]["path"]), 800)
    corners = find_note_corners(img)
    if corners is not None:
        cv2.polylines(img, [corners.astype(np.int32)], True, (0, 255, 0), 6)
    tile = cv2.resize(img, (200, 200))
    p = pred[list(idx["val"]).index(i)]
    cv2.rectangle(tile, (0, 0), (200, 34), (0, 0, 0), -1)
    cv2.putText(tile, f"T {y[i]}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(tile, f"P {p}", (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 255), 1)
    tiles.append(tile)
while len(tiles) % 8:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(OUT, np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]))
print(len(wrong), "errors; sheet written")
