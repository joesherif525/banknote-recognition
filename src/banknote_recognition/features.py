"""Handcrafted features computed from a prepared (warped, normalized) note image.

- hsv: joint Hue/Saturation/Value histogram. Denominations usually differ in
  dominant colour; Value gets few bins so lighting matters less.
- hog: Histogram of Oriented Gradients; captures layout (digits, portrait, borders).
- lbp: uniform Local Binary Pattern histograms on a 2x4 grid; captures print texture.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

FEATURE_KINDS = ("hsv", "hog", "lbp")


def hsv_histogram(note: np.ndarray, bins: tuple[int, int, int] = (16, 4, 4)) -> np.ndarray:
    hsv = cv2.cvtColor(note, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
    return (hist / (hist.sum() + 1e-8)).astype(np.float32)


def hog_features(note: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(note, cv2.COLOR_BGR2GRAY)
    return hog(
        gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
        block_norm="L2-Hys", feature_vector=True,
    ).astype(np.float32)


def lbp_features(note: np.ndarray, grid: tuple[int, int] = (2, 4), points: int = 8, radius: int = 1) -> np.ndarray:
    gray = cv2.cvtColor(note, cv2.COLOR_BGR2GRAY)
    codes = local_binary_pattern(gray, points, radius, method="uniform")
    n_bins = points + 2
    rows, cols = grid
    height, width = codes.shape
    hists = []
    for r in range(rows):
        for c in range(cols):
            cell = codes[r * height // rows:(r + 1) * height // rows, c * width // cols:(c + 1) * width // cols]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            hists.append(hist / (hist.sum() + 1e-8))
    return np.concatenate(hists).astype(np.float32)


EXTRACTORS = {"hsv": hsv_histogram, "hog": hog_features, "lbp": lbp_features}


def extract_all(note: np.ndarray) -> dict[str, np.ndarray]:
    return {kind: EXTRACTORS[kind](note) for kind in FEATURE_KINDS}


def extract(note: np.ndarray, kinds: tuple[str, ...] | list[str]) -> np.ndarray:
    unknown = set(kinds) - set(FEATURE_KINDS)
    if unknown:
        raise ValueError(f"Unknown feature kinds: {sorted(unknown)}")
    return np.concatenate([EXTRACTORS[kind](note) for kind in kinds])
