"""Evaluate the trained model on a folder of labelled photos.

Photos are labelled by their folders: ``<folder>/<currency>/<value>/...``
(deeper folders, e.g. one per physical note, are fine). This fits both
``data/simulated_photos`` (see ``simulate_photos.py``) and your own photos in
``data/incoming``. For a note the model was not trained on (e.g. a $20), the
right answer is "unknown".

Reports accuracy of the best guess, how many photos get an answer, accuracy on
the answered ones, per note and per localization method. With ``--corners``
(the photos.csv written by simulate_photos.py), it also measures how well the
note was located: the overlap (intersection over union) between the found and
the true note outline.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from banknote_recognition.predict import load_bundle, predict_image
from banknote_recognition.preprocess import limit_size, locate_note, read_image
from banknote_recognition.validate_dataset import SUPPORTED_SUFFIXES


def outline_iou(found: np.ndarray | None, true: np.ndarray) -> float:
    """Intersection over union of two convex quadrilaterals (0 when nothing was found)."""
    if found is None:
        return 0.0
    a, b = found.astype(np.float32), true.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/banknote_model.joblib"))
    parser.add_argument("--corners", type=Path, help="photos.csv with true note corners (simulated photos)")
    parser.add_argument("--out", type=Path, default=Path("reports/photo_evaluation.csv"))
    args = parser.parse_args()

    bundle = load_bundle(args.model)
    known = set(bundle["classes"])
    truth = {}
    if args.corners:
        with args.corners.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                truth[Path(row["path"]).resolve()] = row
    images = sorted(p for p in args.folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    images = [p for p in images if len(p.relative_to(args.folder).parts) >= 3]
    if not images:
        print(f"No photos under {args.folder}/<currency>/<value>/")
        return 1
    print(f"Evaluating {len(images)} photos with {args.model}...")

    results = []
    for path in images:
        currency, value = path.relative_to(args.folder).parts[:2]
        label = f"{currency}_{value}"
        image = read_image(path)
        result = predict_image(bundle, image)
        small = limit_size(image)
        location = locate_note(small)
        row = {"path": path.as_posix(), "label": label, "known": label in known, "answer": result["label"],
               "best_guess": result["best_guess"], "inliers": result["inliers"],
               "distance": round(result["distance"], 4), "low_confidence": result["low_confidence"],
               "too_far": result["too_far"], "located_by": location.method}
        info = truth.get(path.resolve())
        if info:
            true_corners = np.array(info["corners"].split(), np.float32).reshape(4, 2)
            found = None if location.corners is None else location.corners * (image.shape[1] / small.shape[1])
            row["background"] = info["background"]
            row["outline_iou"] = round(outline_iou(found, true_corners), 3)
        results.append(row)

    def summary(rows) -> str:
        known_rows = [r for r in rows if r["known"]]
        unknown_rows = [r for r in rows if not r["known"]]
        parts = []
        if known_rows:
            answered = [r for r in known_rows if r["answer"] != "unknown"]
            parts.append(f"best guess right {sum(r['best_guess'] == r['label'] for r in known_rows) / len(known_rows):6.1%}"
                         f"  answered {len(answered) / len(known_rows):6.1%}"
                         f"  right when answered "
                         + (f"{sum(r['answer'] == r['label'] for r in answered) / len(answered):6.1%}" if answered else "   -  "))
        if unknown_rows:
            parts.append(f"unknown note -> 'unknown' {sum(r['answer'] == 'unknown' for r in unknown_rows) / len(unknown_rows):6.1%}")
        if "outline_iou" in rows[0]:
            iou = np.array([r["outline_iou"] for r in rows])
            parts.append(f"outline IoU {iou.mean():.2f} (>=0.8: {(iou >= 0.8).mean():5.1%})")
        return "  ".join(parts)

    print(f"\n{'ALL':<22}{len(results):>5}  {summary(results)}")
    for key, title in (("label", "per note"), ("located_by", "per localization method"), ("background", "per background")):
        if key not in results[0]:
            continue
        print(f"\n{title}:")
        groups = defaultdict(list)
        for r in results:
            groups[r[key]].append(r)
        for name, rows in sorted(groups.items()):
            print(f"  {name:<20}{len(rows):>5}  {summary(rows)}")
    rejected = Counter(("match" if r["low_confidence"] else "") + ("+dist" if r["too_far"] else "")
                       for r in results if r["known"] and r["answer"] == "unknown")
    if rejected:
        print(f"\nknown notes answered 'unknown', failing: {dict(rejected)} (match = too few inliers, dist = distance)")
    wrong = Counter((r["label"], r["answer"]) for r in results if r["answer"] not in ("unknown", r["label"]))
    if wrong:
        print("wrong answers: " + ", ".join(f"{t} as {a} x{n}" for (t, a), n in wrong.most_common()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nPer-photo results: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
