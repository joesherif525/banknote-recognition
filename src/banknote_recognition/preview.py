"""Save a contact sheet of preprocessing stages for a random sample of images.

Each row: input with detected outline (and how it was found) | Canny edges |
background mask (colour back-projection) | warped note | normalized note.
Useful for the report and for spotting detection failures.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2

from banknote_recognition.make_splits import scan_dataset
from banknote_recognition.preprocess import PreprocessConfig, prepare, read_image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("reports/preprocessing_preview.png"))
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = scan_dataset(args.data_dir)
    sample = random.Random(args.seed).sample(rows, min(args.count, len(rows)))
    titles = ["detected", "edges", "background", "warped", "normalized"]
    fig, axes = plt.subplots(len(sample), len(titles), figsize=(17, 2.6 * len(sample)), squeeze=False)
    for r, row in enumerate(sample):
        _, stages = prepare(read_image(row["path"]), PreprocessConfig(), return_stages=True)
        for c, key in enumerate(titles):
            image = stages[key]
            image = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            axes[r, c].imshow(image, cmap="gray" if image.ndim == 2 else None)
            axes[r, c].set_axis_off()
            axes[r, c].set_title(f"{row['label']} - {stages['method']}" if c == 0 else key, fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=80)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
