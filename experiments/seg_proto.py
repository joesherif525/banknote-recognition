"""Prototype: note segmentation by back-projecting the border's colour histogram."""
import sys
from pathlib import Path

import cv2
import numpy as np

from banknote_recognition.preprocess import find_note_corners, limit_size, read_image


def note_mask(image, band=0.06, work_side=320, bins=(8, 16, 16), background_level=0.03,
              min_area=0.08, max_area=0.92):
    """Return (mask at image size, quad corners) or (None, None)."""
    small = limit_size(image, work_side)
    h, w = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    b = max(2, int(band * min(h, w)))
    border = np.zeros((h, w), np.uint8)
    border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = 255
    # Colour bin of every pixel, histogram of the border's bins, then look each pixel's bin up.
    bin_index = [(lab[..., c].astype(np.int32) * n) // 256 for c, n in enumerate(bins)]
    flat = (bin_index[0] * bins[1] + bin_index[1]) * bins[2] + bin_index[2]
    n_bins = int(np.prod(bins))
    hist = np.bincount(flat[border > 0], minlength=n_bins).astype(np.float32)
    everywhere = np.bincount(flat.ravel(), minlength=n_bins).astype(np.float32)
    ratio = (hist / hist.sum()) / (everywhere / everywhere.sum() + 1e-9)
    foreground = (cv2.blur(ratio[flat].astype(np.float32), (7, 7)) < 0.8).astype(np.uint8) * 255
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour) / (h * w)
    if not (min_area <= area <= max_area):
        return None, None
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    scale = image.shape[1] / w
    quad = cv2.boxPoints(cv2.minAreaRect(contour)) * scale
    mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask, quad


if __name__ == "__main__":
    out = sys.argv[1]
    paths = sys.argv[2:]
    if paths == ["SAMPLE"]:  # simulated phone photos of test notes: varied backgrounds and angles
        import random
        random.seed(7)
        paths = random.sample(sorted(str(p) for p in Path("data/simulated_photos/test").rglob("*.jpg")), 40)
    tiles = []
    for p in paths:
        img = limit_size(read_image(p), 640)
        mask, quad = note_mask(img)
        vis = img.copy()
        if mask is not None:
            tint = vis.copy()
            tint[mask == 0] = (tint[mask == 0] * 0.25).astype(np.uint8)
            vis = tint
            cv2.polylines(vis, [quad.astype(np.int32)], True, (0, 255, 255), 4)
        old = find_note_corners(img)
        if old is not None:
            cv2.polylines(vis, [old.astype(np.int32)], True, (0, 255, 0), 2)
        tiles.append(cv2.resize(vis, (200, 200)))
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]))
