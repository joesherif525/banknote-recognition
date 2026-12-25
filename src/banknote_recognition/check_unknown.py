"""Check how the trained model handles notes it was never trained on.

Runs the model on every image under a folder and reports, per first-level
subfolder (e.g. currency), how many were rejected as "unknown" and what the
rest were mistaken for. Ideally every image is "unknown". Also says which
check rejected each image: the matching check (too few RANSAC inliers; for
models without verification, too low a classifier confidence), the distance
check (too far from every training picture), or both.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from banknote_recognition.predict import load_bundle, predict_image
from banknote_recognition.preprocess import read_image
from banknote_recognition.validate_dataset import SUPPORTED_SUFFIXES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/banknote_model.joblib"))
    parser.add_argument("--out", type=Path, default=Path("reports/unknown_check.csv"))
    args = parser.parse_args()

    bundle = load_bundle(args.model)
    images = sorted(p for p in args.folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not images:
        print(f"No images under {args.folder}")
        return 1
    print(f"Checking {len(images)} images with {args.model}...")

    results = []
    for path in images:
        inner = path.relative_to(args.folder).parts
        result = predict_image(bundle, read_image(path))
        results.append({
            "path": path.as_posix(),
            "folder": inner[0] if len(inner) > 1 else ".",
            "answer": result["label"],
            "best_guess": result["best_guess"],
            "inliers": result["inliers"],
            "confidence": round(result["confidence"], 4),
            "distance": round(result["distance"], 4),
            "low_confidence": result["low_confidence"],  # the same decisions predict_image made
            "too_far": result["too_far"],
        })

    by_folder = defaultdict(list)
    for r in results:
        by_folder[r["folder"]].append(r)
    print(f"\n{'folder':<16}{'images':>7}{'unknown':>9}  rejected by (match / dist / both)  mistaken for")
    for folder, rows in sorted(by_folder.items()) + [("ALL", results)]:
        unknown = [r for r in rows if r["answer"] == "unknown"]
        conf_only = sum(r["low_confidence"] and not r["too_far"] for r in unknown)
        dist_only = sum(r["too_far"] and not r["low_confidence"] for r in unknown)
        both = len(unknown) - conf_only - dist_only
        wrong = Counter(r["answer"] for r in rows if r["answer"] != "unknown").most_common(3)
        print(f"{folder:<16}{len(rows):>7}{len(unknown) / len(rows):>9.0%}  "
              f"{conf_only:>5} / {dist_only:>4} / {both:>4}            "
              + (", ".join(f"{label} x{n}" for label, n in wrong) or "-"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nPer-image results: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
