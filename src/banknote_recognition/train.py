"""Train and evaluate banknote classifiers.

Two modes:

- ``--compare``: fit every feature combination x model on *train* and score on
  *val*. Writes ``reports/comparison.csv``. The test split is not touched.
- default: fit the chosen features/model on train. With VLAD features the
  classifier's top-3 guesses are then checked geometrically (SIFT matching +
  RANSAC against training photos, see ``matching.py``). The "unknown" cut-offs
  are set on val, so that together the two checks answer ``--val-coverage`` of
  the validation pictures, and the model is evaluated once on test. Saves the
  model bundle and the test report (metrics.json, classification report,
  confusion matrix, test_predictions.csv).

Simulated phone photos (``simulate_photos.py``, ``--photos``) are used by the
default VLAD model: photos of the training notes are added to training (the
classifier and the distance check, not as RANSAC references), photos of the
validation notes help set the "unknown" cut-offs, and photos of the test notes
are scored separately. The comparison mode uses the pictures only.

Global features (hsv, hog, lbp) are computed on the warped note, and training
images get a 180-degree rotated copy, because a note can be photographed upside
down. Local SIFT-based features (sift, vlad) are rotation-invariant, so for
them the copy would be an exact duplicate and is dropped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from banknote_recognition.bovw import Vocabulary, VladEncoder, rootsift, sample_descriptors, sift_raw
from banknote_recognition.features import FEATURE_KINDS, extract_all
from banknote_recognition.matching import GeometricVerifier
from banknote_recognition.preprocess import PreprocessConfig, prepare, read_image

LOCAL_KINDS = ("sift", "vlad")  # built from SIFT keypoints: rotation-invariant, need a fitted encoder
ALL_KINDS = FEATURE_KINDS + LOCAL_KINDS
COMBINATIONS = [("hsv",), ("hog",), ("lbp",), ("sift",), ("vlad",), ("hsv", "hog"), ("hsv", "lbp"),
                ("hsv", "hog", "lbp"), ("hsv", "sift"), ("hsv", "vlad")]
MODELS = ("svm", "rf", "linsvm")
FEATURE_VERSION = 4  # bump when preprocessing/feature code changes, to invalidate caches


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _file_key(path: str) -> str:
    stat = Path(path).stat()
    return f"{Path(path).as_posix()}|{stat.st_size}|{stat.st_mtime_ns}"


def cached_per_file(store_file: Path, paths: list[str], worker, n_jobs: int, what: str) -> list:
    """Return worker(path) for every path, computing only what the cache lacks.

    The cache is keyed by file (path, size, modification time), not by split,
    so re-splitting or adding new images only processes the new files.
    """
    store = joblib.load(store_file) if store_file.exists() else {}
    keys = [_file_key(p) for p in paths]
    missing = [(k, p) for k, p in dict(zip(keys, paths)).items() if k not in store]
    if missing:
        print(f"Extracting {what} from {len(missing)} images ({len(store)} already cached)...")
        results = Parallel(n_jobs=n_jobs, verbose=1)(delayed(worker)(p) for _, p in missing)
        store.update({k: r for (k, _), r in zip(missing, results)})
        store_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(store, store_file)
    return [store[k] for k in keys]


def _features_for(path: str, config: PreprocessConfig):
    import cv2

    note = prepare(read_image(path), config)
    return extract_all(note), extract_all(cv2.rotate(note, cv2.ROTATE_180))


def compute_features(rows, config: PreprocessConfig, cache_dir: Path, n_jobs: int):
    """Return {split: (features_by_kind, labels)}; train rows come as (upright, rotated) pairs."""
    config_key = hashlib.sha1(json.dumps([FEATURE_VERSION, asdict(config)]).encode()).hexdigest()[:10]
    results = cached_per_file(cache_dir / f"features_{config_key}.joblib", [r["path"] for r in rows],
                              partial(_features_for, config=config), n_jobs, "image features")
    data = {}
    for split in ("train", "val", "test"):
        feats = {kind: [] for kind in FEATURE_KINDS}
        labels = []
        for row, (upright, rotated) in zip(rows, results):
            if row["split"] != split:
                continue
            for variant in ((upright, rotated) if split == "train" else (upright,)):
                for kind in FEATURE_KINDS:
                    feats[kind].append(variant[kind])
                labels.append(row["label"])
        data[split] = ({k: np.array(v) for k, v in feats.items()}, np.array(labels))
    return data


def _sift_for(path: str):
    """Keypoint positions and raw uint8 descriptors (4x smaller to cache than float RootSIFT)."""
    _, keypoints, raw = sift_raw(read_image(path))
    return np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2), raw


def load_photo_rows(photos_dir: Path, rows) -> list[dict[str, str]]:
    """Simulated phone photos (simulate_photos.py), each checked to come from a picture in the same split."""
    listing = photos_dir / "photos.csv"
    if not listing.exists():
        return []
    split_of = {r["path"]: r["split"] for r in rows}
    photo_rows = load_manifest(listing)
    stale = [p for p in photo_rows if split_of.get(p["source"]) != p["split"]]
    if stale:
        raise SystemExit(f"{len(stale)} simulated photos come from pictures that are not in the same split any more "
                         f"(e.g. {stale[0]['source']}). Run simulate_photos again after make_splits.")
    return photo_rows


def add_local_features(data, rows, cache_dir: Path, n_jobs: int, kinds, n_words: int, n_centres: int,
                       seed: int, extra_paths=()):
    """Fit BoVW / VLAD encoders on training descriptors and add 'sift' / 'vlad' vectors to every split.

    Returns (encoders, local, extra_local) where local[i] = (keypoint xy, raw descriptors) of manifest
    row i, and extra_local the same for ``extra_paths`` (e.g. simulated photos), which are not encoded.
    """
    paths = [r["path"] for r in rows] + list(extra_paths)
    everything = cached_per_file(cache_dir / f"sift_v{FEATURE_VERSION}.joblib", paths, _sift_for, n_jobs,
                                 "SIFT keypoints")
    local, extra_local = everything[:len(rows)], everything[len(rows):]
    ids = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("train", "val", "test")}
    sample = sample_descriptors([local[i][1] for i in ids["train"]], seed=seed)
    encoders = {}
    if "sift" in kinds:
        encoders["sift"] = Vocabulary(n_words, seed).fit(sample)
    if "vlad" in kinds:
        encoders["vlad"] = VladEncoder(n_centres, seed).fit(sample)
    for kind, encoder in encoders.items():
        for split, split_ids in ids.items():
            vectors = np.array([encoder.encode(rootsift(local[i][1])) for i in split_ids])
            # Train rows are stored as (upright, rotated) pairs; local features are rotation-invariant.
            data[split][0][kind] = np.repeat(vectors, 2, axis=0) if split == "train" else vectors
    return encoders, local, extra_local


def stack(feats: dict[str, np.ndarray], kinds) -> np.ndarray:
    return np.hstack([feats[k] for k in kinds])


def training_set(train_x, train_y, kinds):
    """Training matrix and labels, without the duplicate rotated rows when every feature is local."""
    X = stack(train_x, kinds)
    if all(kind in LOCAL_KINDS for kind in kinds):
        return X[::2], train_y[::2]
    return X, train_y


def make_model(name: str, seed: int) -> Pipeline:
    if name == "svm":
        return Pipeline([
            ("scale", StandardScaler()),
            # Platt scaling via CalibratedClassifierCV gives probabilities for the "unknown" threshold.
            ("clf", CalibratedClassifierCV(SVC(C=10, gamma="scale", class_weight="balanced"),
                                           cv=3, ensemble=False)),
        ])
    if name == "rf":
        return Pipeline([
            ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=seed)),
        ])
    if name == "linsvm":
        # Linear SVM: the standard classifier for high-dimensional, L2-normalized VLAD vectors.
        return Pipeline([
            ("clf", CalibratedClassifierCV(LinearSVC(C=1, class_weight="balanced"), cv=3, ensemble=False)),
        ])
    raise ValueError(f"Unknown model: {name}")


def choose_threshold(confidence: np.ndarray, coverage: float) -> float:
    """Confidence cut-off that still answers ``coverage`` of the known validation notes.

    Its job is to reject inputs unlike any known note (other currencies,
    non-banknotes), not to hide mistakes on known notes.
    """
    return float(np.quantile(confidence, 1 - coverage))


def joint_thresholds(score: np.ndarray, distance: np.ndarray, coverage: float) -> tuple[float, float]:
    """Cut-offs for two checks (score >= a, distance <= b) that *together* answer ``coverage`` of val.

    Both checks get the same per-check quantile q, raised from ``coverage``
    until the share of validation notes passing both reaches ``coverage``.
    (Giving each check ``coverage`` on its own answers fewer notes overall,
    because the two checks reject partly different notes.)
    """
    for q in np.linspace(coverage, 1.0, 401):
        a, b = float(np.quantile(score, 1 - q)), float(np.quantile(distance, q))
        if ((score >= a) & (distance <= b)).mean() >= coverage:
            return a, b
    return float(score.min()), float(distance.max())


def save_confusion_matrix(y_true, y_pred, classes, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    size = max(6, 0.5 * len(classes) + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(ax=ax, xticks_rotation=90, colorbar=False)
    ax.set_title("Test confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_compare(data, seed: int, reports_dir: Path) -> None:
    (train_x, train_y), (val_x, val_y) = data["train"], data["val"]
    results = []
    for kinds in [k for k in COMBINATIONS if set(k) <= set(train_x)]:
        for model_name in MODELS:
            model = make_model(model_name, seed).fit(*training_set(train_x, train_y, kinds))
            pred = model.predict(stack(val_x, kinds))
            results.append({"features": "+".join(kinds), "model": model_name,
                            "val_accuracy": round(accuracy_score(val_y, pred), 4),
                            "val_macro_f1": round(f1_score(val_y, pred, average="macro"), 4)})
            print(f"{results[-1]['features']:<14} {model_name:<6} acc={results[-1]['val_accuracy']:.4f} "
                  f"macroF1={results[-1]['val_macro_f1']:.4f}", flush=True)
    out = reports_dir / "comparison.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    best = max(results, key=lambda r: r["val_macro_f1"])
    print(f"\nBest on validation: {best['features']} + {best['model']} (macro F1 {best['val_macro_f1']})")
    print(f"Wrote {out}. Train the final model with: --features {best['features'].replace('+', ',')} "
          f"--model {best['model']}")


def build_verifier(data, rows, local, extra_vlad=None) -> GeometricVerifier:
    train_ids = [i for i, r in enumerate(rows) if r["split"] == "train"]
    return GeometricVerifier(
        labels=[rows[i]["label"] for i in train_ids],
        paths=[rows[i]["path"] for i in train_ids],
        keypoints_xy=[local[i][0] for i in train_ids],
        descriptors=[local[i][1] for i in train_ids],
        vlad=data["train"][0]["vlad"][::2],  # one row per training photo
        extra_vlad=extra_vlad,
    )


def verify_many(verifier: GeometricVerifier, local_items, vlad, proba, classes):
    """Verified label, inlier count and distance to the nearest training image, per image."""
    checks = Parallel(n_jobs=16, prefer="threads")(  # OpenCV releases the GIL, so threads run in parallel
        delayed(verifier.verify)(xy, raw, v, dict(zip(classes, p)))
        for (xy, raw), v, p in zip(local_items, vlad, proba))
    labels = np.array([c.label for c in checks])
    inliers = np.array([c.inliers.get(c.label, 0) for c in checks])
    distances = np.array([verifier.novelty_distance(v) for v in vlad])
    return labels, inliers, distances


def verify_split(verifier: GeometricVerifier, data, rows, local, split: str, proba, classes):
    ids = [i for i, r in enumerate(rows) if r["split"] == split]
    return verify_many(verifier, [local[i] for i in ids], data[split][0]["vlad"], proba, classes)


def write_predictions(path: Path, items) -> None:
    """items: (image path, kind, true label, prediction, inliers, distance, answered) per test image."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "kind", "label", "prediction", "inliers", "distance", "answered"])
        for p, kind, label, pred, inl, dist, ok in items:
            writer.writerow([p, kind, label, pred, int(inl), round(float(dist), 4), bool(ok)])


def run_final(data, kinds, model_name, seed, coverage, config, model_out: Path, reports_dir: Path,
              encoders: dict, test_samples: list, rows=None, local=None, photos=None) -> None:
    """``photos``: {split: {"vlad", "labels", "local", "paths"}} of simulated phone photos, or None."""
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = data["train"], data["val"], data["test"]
    X_train, y_train = training_set(train_x, train_y, kinds)
    if photos:  # simulated phone photos of the training notes (VLAD-only models)
        X_train = np.vstack([X_train, photos["train"]["vlad"]])
        y_train = np.concatenate([y_train, photos["train"]["labels"]])
    model = make_model(model_name, seed).fit(X_train, y_train)
    classes = np.array(model.classes_)

    val_proba = model.predict_proba(stack(val_x, kinds))
    test_proba = model.predict_proba(stack(test_x, kinds))
    val_clf, test_clf = classes[val_proba.argmax(axis=1)], classes[test_proba.argmax(axis=1)]
    val_conf, test_conf = val_proba.max(axis=1), test_proba.max(axis=1)
    print(f"Classifier alone: val accuracy {accuracy_score(val_y, val_clf):.4f}")

    verifier = neighbours = None
    inlier_threshold = None
    photo_metrics: dict = {}
    predictions = []
    if rows is not None and "vlad" in kinds:
        verifier = build_verifier(data, rows, local, photos["train"]["vlad"] if photos else None)
        print("Geometric verification of the top-3 classes on val and test...", flush=True)
        val_pred, val_inl, val_dist = verify_split(verifier, data, rows, local, "val", val_proba, classes)
        test_pred, test_inl, test_dist = verify_split(verifier, data, rows, local, "test", test_proba, classes)
        print(f"With verification:  val accuracy {accuracy_score(val_y, val_pred):.4f}")
        # "unknown" if too few geometrically consistent matches, or too far from every training image.
        # The cut-offs are set on the validation pictures and, if present, their simulated phone photos.
        cal_inl, cal_dist = val_inl, val_dist
        if photos:
            print("Verification of the simulated phone photos (val and test)...", flush=True)
            checked = {}
            for split in ("val", "test"):
                p = photos[split]
                proba = model.predict_proba(p["vlad"])
                checked[split] = verify_many(verifier, p["local"], p["vlad"], proba, classes) + (classes[proba.argmax(1)],)
            cal_inl = np.concatenate([val_inl, checked["val"][1]])
            cal_dist = np.concatenate([val_dist, checked["val"][2]])
        inlier_threshold, distance_threshold = joint_thresholds(cal_inl, cal_dist, coverage)
        threshold = choose_threshold(val_conf, coverage)  # kept for reference; verification decides
        accepted = (test_inl >= inlier_threshold) & (test_dist <= distance_threshold)
        val_accepted = (val_inl >= inlier_threshold) & (val_dist <= distance_threshold)
        test_rows = [r for r in rows if r["split"] == "test"]
        predictions += [(r["path"], "picture", y, p, i, d, a) for r, y, p, i, d, a
                        in zip(test_rows, test_y, test_pred, test_inl, test_dist, accepted)]
        if photos:
            for split in ("val", "test"):
                pred, inl, dist, clf = checked[split]
                y = photos[split]["labels"]
                ok = (inl >= inlier_threshold) & (dist <= distance_threshold)
                photo_metrics[f"{split}_photos"] = {
                    "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
                    "accuracy_classifier_only": float(accuracy_score(y, clf)), "coverage": float(ok.mean()),
                    "accuracy_on_accepted": float((pred[ok] == y[ok]).mean()) if ok.any() else None,
                }
            predictions += [(path, "simulated photo", y, p, i, d, a) for path, y, p, i, d, a
                            in zip(photos["test"]["paths"], photos["test"]["labels"], *checked["test"][:3],
                                   (checked["test"][1] >= inlier_threshold) & (checked["test"][2] <= distance_threshold))]
            photo_metrics["n_train_photos"] = int(len(photos["train"]["labels"]))
            print(f"Simulated phone photos: val {photo_metrics['val_photos']}, test {photo_metrics['test_photos']}")
    else:
        val_pred, test_pred = val_clf, test_clf
        neighbours = NearestNeighbors(n_neighbors=1).fit(X_train)
        val_dist = neighbours.kneighbors(stack(val_x, kinds))[0].ravel()
        test_dist = neighbours.kneighbors(stack(test_x, kinds))[0].ravel()
        threshold, distance_threshold = joint_thresholds(val_conf, val_dist, coverage)
        accepted = (test_conf >= threshold) & (test_dist <= distance_threshold)
        val_accepted = (val_conf >= threshold) & (val_dist <= distance_threshold)

    metrics = {
        "features": list(kinds), "model": model_name, "geometric_verification": verifier is not None,
        "n_train": int(len(y_train)), "n_val": int(len(val_y)), "n_test": int(len(test_y)),
        "test_accuracy": float(accuracy_score(test_y, test_pred)),
        "test_macro_f1": float(f1_score(test_y, test_pred, average="macro")),
        "test_accuracy_classifier_only": float(accuracy_score(test_y, test_clf)),
        "val_accuracy": float(accuracy_score(val_y, val_pred)),
        "val_accuracy_classifier_only": float(accuracy_score(val_y, val_clf)),
        "unknown_threshold": threshold, "distance_threshold": distance_threshold,
        "inlier_threshold": inlier_threshold, "threshold_val_coverage": coverage,
        "val_coverage": float(val_accepted.mean()),
        "test_coverage": float(accepted.mean()),
        "test_accuracy_on_accepted": float((test_pred[accepted] == test_y[accepted]).mean()) if accepted.any() else None,
    }
    currency = np.array([label.split("_")[0] for label in test_y])
    metrics["test_accuracy_by_currency"] = {
        c: float((test_pred[currency == c] == test_y[currency == c]).mean()) for c in sorted(set(currency))
    }
    metrics.update(photo_metrics)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if predictions:
        write_predictions(reports_dir / "test_predictions.csv", predictions)
    report = classification_report(test_y, test_pred, labels=list(classes), zero_division=0)
    (reports_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    save_confusion_matrix(test_y, test_pred, list(classes), reports_dir / "confusion_matrix.png")

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": list(classes), "features": list(kinds), "model_name": model_name,
                 "preprocess": asdict(config), "threshold": threshold, "encoders": encoders,
                 "vocabulary": encoders.get("sift"),  # older bundles used this key
                 "neighbours": neighbours, "distance_threshold": distance_threshold,
                 "verifier": verifier, "inlier_threshold": inlier_threshold,
                 # Held-out test photos (path, label), so a demo can show images the model never trained on.
                 "test_samples": test_samples or [], "metrics": metrics}, model_out)

    print(report)
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {model_out}; reports in {reports_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--compare", action="store_true", help="compare feature/model combinations on val")
    parser.add_argument("--features", default="vlad", help="comma list from: " + ",".join(ALL_KINDS))
    parser.add_argument("--model", choices=MODELS, default="linsvm")
    parser.add_argument("--no-verify", action="store_true", help="skip geometric verification (VLAD models)")
    parser.add_argument("--words", type=int, default=400, help="BoVW vocabulary size ('sift' features)")
    parser.add_argument("--centres", type=int, default=128, help="VLAD k-means centres ('vlad' features)")
    parser.add_argument("--val-coverage", type=float, default=0.95,
                        help="share of known validation notes that must still get an answer (not 'unknown')")
    parser.add_argument("--photos", default="data/simulated_photos",
                        help="simulated phone photos from simulate_photos.py, used if <dir>/photos.csv exists (VLAD "
                             "models with verification): train photos join training, val photos the 'unknown' "
                             "cut-offs, test photos are scored separately. 'none' to leave them out")
    parser.add_argument("--no-detect", action="store_true", help="skip note detection (images already cropped)")
    parser.add_argument("--model-out", type=Path, default=Path("models/banknote_model.joblib"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    config = PreprocessConfig(detect_note=not args.no_detect)
    data = compute_features(rows, config, args.cache_dir, args.jobs)
    for split in ("train", "val", "test"):
        if len(data[split][1]) == 0:
            parser.error(f"split '{split}' is empty; check {args.manifest}")
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    kinds = tuple(k.strip() for k in args.features.split(",") if k.strip())
    if not args.compare and (not kinds or set(kinds) - set(ALL_KINDS)):
        parser.error(f"--features must be a comma list from {ALL_KINDS}")
    local_kinds = set(LOCAL_KINDS) if args.compare else set(kinds) & set(LOCAL_KINDS)
    verify = not args.compare and "vlad" in kinds and not args.no_verify
    photo_rows = []
    if verify and kinds == ("vlad",) and args.photos.lower() != "none":
        photo_rows = load_photo_rows(Path(args.photos), rows)
        if photo_rows:
            print(f"Using {len(photo_rows)} simulated phone photos from {args.photos}")
    encoders, local, photo_local = {}, None, []
    if local_kinds:
        encoders, local, photo_local = add_local_features(data, rows, args.cache_dir, args.jobs, local_kinds,
                                                          args.words, args.centres, args.seed,
                                                          [p["path"] for p in photo_rows])
    photos = None
    if photo_rows:
        vlad = np.array([encoders["vlad"].encode(rootsift(raw)) for _, raw in photo_local])
        photos = {}
        for split in ("train", "val", "test"):
            ids = [i for i, p in enumerate(photo_rows) if p["split"] == split]
            photos[split] = {"vlad": vlad[ids], "labels": np.array([photo_rows[i]["label"] for i in ids]),
                             "local": [photo_local[i] for i in ids], "paths": [photo_rows[i]["path"] for i in ids]}
    if args.compare:
        run_compare(data, args.seed, args.reports_dir)
    else:
        test_samples = [(r["path"], r["label"]) for r in rows if r["split"] == "test"]
        if photos:  # the app's "Random test photo" also picks simulated phone photos of test notes
            test_samples += list(zip(photos["test"]["paths"], photos["test"]["labels"].tolist()))
        run_final(data, kinds, args.model, args.seed, args.val_coverage, config, args.model_out,
                  args.reports_dir, {k: encoders[k] for k in kinds if k in encoders}, test_samples,
                  rows if verify else None, local if verify else None, photos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
