"""Show validation photos that got no localization and were misclassified, with the back-projection mask."""
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent))
from seg_proto import note_mask  # noqa: E402

from banknote_recognition.preprocess import limit_size, read_image  # noqa: E402
from banknote_recognition.train import load_manifest  # noqa: E402

CACHE, OUT = Path(sys.argv[1]), sys.argv[2]
rows = load_manifest(Path("data/splits/manifest.csv"))
y = np.array([r["label"] for r in rows])
idx = {s: np.array([i for i, r in enumerate(rows) if r["split"] == s]) for s in ("train", "val")}
feats = joblib.load(CACHE / "sift_seg_0.7.joblib")
V = joblib.load(CACHE / "vlad_seg_0.7.joblib")
pred = LinearSVC(C=1).fit(V[idx["train"]], y[idx["train"]]).predict(V[idx["val"]])
bad = [i for i, p in zip(idx["val"], pred) if p != y[i] and feats[i][2] is None]
print(len(bad), "misclassified with no localization")
tiles = []
for i in bad[:32]:
    img = limit_size(read_image(rows[i]["path"]), 640)
    mask, quad = note_mask(img)
    vis = img.copy()
    if mask is not None:
        vis[mask == 0] = (vis[mask == 0] * 0.25).astype(np.uint8)
        cv2.polylines(vis, [quad.astype(np.int32)], True, (0, 255, 255), 4)
    tiles.append(cv2.resize(vis, (200, 200)))
while len(tiles) % 8:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(OUT, np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]))
