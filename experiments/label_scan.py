"""Out-of-fold check of every picture's label: 5-fold VLAD + linear SVM + RANSAC verification.

Every picture is classified by a model trained on the other four folds (copy groups stay in
one fold), and the pictures whose answer differs from their folder are listed, strongest
disagreement first. Look at each one: a real mislabel goes into data/usd_label_fixes.csv.

Needs a trained model (for its VLAD encoder) and the SIFT cache that training writes.
Run from the project folder:
    .venv\\Scripts\\python.exe experiments\\label_scan.py reports\\label_scan.csv
"""
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

from banknote_recognition.bovw import rootsift
from banknote_recognition.matching import GeometricVerifier
from banknote_recognition.train import FEATURE_VERSION, cached_per_file, _sift_for, load_manifest, make_model

out = Path(sys.argv[1])
rows = load_manifest(Path("data/splits/manifest.csv"))
local = cached_per_file(Path(f"data/processed/sift_v{FEATURE_VERSION}.joblib"), [r["path"] for r in rows],
                        _sift_for, -1, "SIFT keypoints")
encoder = joblib.load("models/banknote_model.joblib")["encoders"]["vlad"]  # fitted on training descriptors only
vlad = np.array([encoder.encode(rootsift(raw)) for _, raw in local])
labels = np.array([r["label"] for r in rows])
groups = np.array([r["group"] for r in rows])

results = [None] * len(rows)
for fold, (fit, held) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(vlad, labels, groups)):
    model = make_model("linsvm", 42).fit(vlad[fit], labels[fit])
    classes = list(model.classes_)
    proba = model.predict_proba(vlad[held])
    verifier = GeometricVerifier(labels[fit], [rows[i]["path"] for i in fit], [local[i][0] for i in fit],
                                 [local[i][1] for i in fit], vlad[fit])
    checks = Parallel(n_jobs=16, prefer="threads")(
        delayed(verifier.verify)(local[i][0], local[i][1], vlad[i], dict(zip(classes, p))) for i, p in zip(held, proba))
    for i, p, c in zip(held, proba, checks):
        ref = verifier.paths[c.reference] if c.reference is not None else ""
        results[i] = {"path": rows[i]["path"], "given": labels[i], "classifier": classes[int(p.argmax())],
                      "classifier_p": round(float(p.max()), 3), "verified": c.label,
                      "inliers_verified": c.inliers.get(c.label, 0), "inliers_given": c.inliers.get(labels[i], -1),
                      "best_reference": ref}
    print(f"fold {fold}: {sum(results[i]['verified'] != labels[i] for i in held)} disagreements of {len(held)}", flush=True)

with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
flagged = [r for r in results if r["verified"] != r["given"]]
print(f"{len(flagged)} pictures where the out-of-fold answer differs from the folder label")
for r in sorted(flagged, key=lambda r: -r["inliers_verified"]):
    print(f"  {r['path']}: given {r['given']}, verified {r['verified']} ({r['inliers_verified']} inliers; "
          f"given class {r['inliers_given']}), classifier {r['classifier']} {r['classifier_p']}")
