"""Predict a banknote's currency and denomination from one photo."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np

from banknote_recognition.bovw import MAX_SIDE, draw_keypoints, rootsift, sift_raw
from banknote_recognition.features import extract
from banknote_recognition.preprocess import PreprocessConfig, limit_size, prepare, read_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "banknote_model.joblib"
LOCAL_KINDS = ("sift", "vlad")


def load_bundle(path: Path = DEFAULT_MODEL) -> dict:
    bundle = joblib.load(path)
    bundle["config"] = PreprocessConfig(**{**bundle["preprocess"], "size": tuple(bundle["preprocess"]["size"])})
    if not bundle.get("encoders"):  # bundles from before VLAD stored the BoVW vocabulary on its own
        bundle["encoders"] = {"sift": bundle.get("vocabulary")}
    return bundle


def resolve(path: str | Path) -> Path:
    """Paths stored in the model are relative to the project folder."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def draw_matches(query: np.ndarray, reference_path: str, matches, max_lines: int = 60) -> np.ndarray:
    """Photo and its best-matching training photo side by side, joined by RANSAC-inlier matches."""
    reference = limit_size(read_image(resolve(reference_path)), MAX_SIDE)  # same scale as its stored keypoints
    gap = 16
    height = max(query.shape[0], reference.shape[0])
    canvas = np.full((height, query.shape[1] + gap + reference.shape[1], 3), 255, np.uint8)
    canvas[:query.shape[0], :query.shape[1]] = query
    canvas[:reference.shape[0], query.shape[1] + gap:] = reference
    inliers = [(q, r) for q, r, ok in matches if ok]
    step = max(1, len(inliers) // max_lines)
    for q, r in inliers[::step]:
        p1 = (int(q[0]), int(q[1]))
        p2 = (int(r[0]) + query.shape[1] + gap, int(r[1]))
        cv2.line(canvas, p1, p2, (40, 200, 40), 2, cv2.LINE_AA)
        cv2.circle(canvas, p1, 5, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 5, (0, 220, 255), -1, cv2.LINE_AA)
    return canvas


def predict_image(bundle: dict, image: np.ndarray, top_k: int = 3, details: bool = False) -> dict:
    """Return the label (or "unknown"), the evidence behind it, and the top-k candidates.

    With a geometric verifier (VLAD models), the candidates' percentages are
    each class's share of the RANSAC-verified keypoint matches; otherwise they
    are classifier probabilities. With ``details=True`` the result also holds
    the intermediate images ("stages") for display.
    """
    if details:
        note, stages = prepare(image, bundle["config"], return_stages=True)
    else:
        note, stages = prepare(image, bundle["config"]), {}
    features, encoders, classes = bundle["features"], bundle["encoders"], list(bundle["classes"])

    small = xy = raw = descriptors = None
    n_keypoints = None
    if any(kind in LOCAL_KINDS for kind in features):
        small, keypoints, raw = sift_raw(image)
        descriptors = rootsift(raw)
        xy = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)
        n_keypoints = len(keypoints)
        if details:
            stages["sift"] = draw_keypoints(small, keypoints)
    parts = [encoders[k].encode(descriptors) if k in LOCAL_KINDS else extract(note, [k]) for k in features]
    vector = np.concatenate(parts)[None, :]
    proba = bundle["model"].predict_proba(vector)[0]
    classifier_top = [(classes[i], float(proba[i])) for i in np.argsort(proba)[::-1][:top_k]]

    verifier = bundle.get("verifier")
    inliers = reference = None
    top_from_matches = False  # True when the top-k percentages are shares of verified matches
    if verifier is not None:
        vlad = encoders["vlad"].encode(descriptors)
        check = verifier.verify(xy, raw, vlad, dict(zip(classes, proba)), keep_matches=details)
        label = check.label
        inliers = check.inliers.get(label, 0)
        total = sum(check.inliers.values())
        if total > 0:
            top = sorted(((c, n / total) for c, n in check.inliers.items()), key=lambda t: -t[1])[:top_k]
            top_from_matches = True
        else:  # no keypoint matched any training picture: fall back to the classifier's probabilities
            top = classifier_top
        confidence = dict(top).get(label, float(proba[classes.index(label)]))
        distance = verifier.novelty_distance(vlad)
        low_confidence = inliers < bundle["inlier_threshold"]
        if check.reference is not None:
            reference = verifier.paths[check.reference]
            if details and check.matches:
                try:
                    stages["matches"] = draw_matches(small, reference, check.matches)
                except (OSError, ValueError):  # training photo moved or unreadable: skip the picture
                    pass
    else:
        top = classifier_top
        label, confidence = top[0]
        distance = float(bundle["neighbours"].kneighbors(vector)[0][0, 0])
        low_confidence = confidence < bundle["threshold"]
    too_far = distance > bundle["distance_threshold"]
    return {
        "label": "unknown" if (low_confidence or too_far) else label,
        "best_guess": label,
        "confidence": confidence,
        "distance": distance,
        "low_confidence": low_confidence,
        "too_far": too_far,
        "inliers": inliers,
        "reference": reference,
        "top": top,
        "top_from_matches": top_from_matches,
        "note": note,
        "keypoints": n_keypoints,
        "stages": stages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    bundle = load_bundle(args.model)
    for path in args.images:
        result = predict_image(bundle, read_image(path))
        candidates = ", ".join(f"{label} {p:.0%}" for label, p in result["top"])
        evidence = f"{result['inliers']} matching keypoints; " if result["inliers"] is not None else ""
        print(f"{path}: {result['label']} ({evidence}top: {candidates})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
