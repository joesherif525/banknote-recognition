"""Image preprocessing: find the banknote, flatten it, and normalize it.

Pipeline (each step can be shown in the report via ``prepare(..., return_stages=True)``):

1. Downscale large photos so processing time is predictable.
2. Locate the note (``locate_note``). A picture that is itself banknote-shaped
   (at least ``CROPPED_ASPECT`` times as wide as tall) is taken to be already
   cropped to the note: camera photos are 1.33 (4:3) or 1.78 (16:9), banknotes
   2.0-2.6. Otherwise, trying in order:
   a. Edge outline: grayscale -> Gaussian blur -> Canny -> dilation -> largest
      external contour; accepted if it is a clean convex 4-corner polygon.
   b. Background removal by colour back-projection: the photo's border is
      mostly background, so colours over-represented in the border (compared
      with the whole photo) are background. The remaining largest, roughly
      rectangular region is the note. This works where edges fail, e.g. on
      grass, whose texture fills the edge map.
   c. The rotated bounding box of the largest edge contour (folded notes on
      plain backgrounds), if it doesn't cover nearly the whole photo.
3. Perspective-warp the note to a fixed landscape size (banknotes are ~2:1).
4. Denoise (Gaussian or median filter).
5. Contrast normalization with CLAHE on the L channel of LAB, so colors used
   by the HSV histogram are preserved while lighting differences shrink.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

NOTE_SIZE = (256, 128)  # (width, height)
# Pictures at least this elongated are already cropped to the note. Without this rule, background
# removal on a tight crop treats the note's own edge colours as background and keeps only its middle.
CROPPED_ASPECT = 1.9


@dataclass(frozen=True)
class PreprocessConfig:
    size: tuple[int, int] = NOTE_SIZE
    detect_note: bool = True
    denoise: str = "gaussian"  # "none", "gaussian" or "median"
    clahe: bool = True


@dataclass
class NoteLocation:
    corners: np.ndarray | None  # 4 corners (tl, tr, br, bl) in image pixels, or None
    method: str                 # "already cropped", "edge outline", "background removal", "edge box", "not found"
    foreground: np.ndarray | None = None  # back-projection foreground mask (image size), if computed


def read_image(path: str | Path) -> np.ndarray:
    """Read a BGR image; works with non-ASCII Windows paths unlike cv2.imread."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def limit_size(image: np.ndarray, max_side: int = 1024) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return image
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def order_corners(points: np.ndarray) -> np.ndarray:
    """Return corners ordered top-left, top-right, bottom-right, bottom-left.

    The corners are sorted by angle around their centre (clockwise on screen,
    where y points down), then rotated so the corner with the smallest x + y
    comes first. This never gives a crossed ("bow-tie") outline, even for a
    note turned by about 45 degrees, where picking each corner by the extremes
    of x + y and y - x can choose the same corner twice.
    """
    points = points.reshape(4, 2).astype(np.float32)
    centre = points.mean(axis=0)
    ring = points[np.argsort(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))]
    return np.roll(ring, -int(np.argmin(ring.sum(axis=1))), axis=0).astype(np.float32)


def edge_map(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # Dilation closes small gaps in the note outline so it forms one contour.
    return cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)


def _largest_edge_contour(image: np.ndarray, min_area_ratio: float = 0.15, max_area_ratio: float = 0.95):
    """Largest external edge contour whose area is a plausible note size, or None."""
    image_area = image.shape[0] * image.shape[1]
    contours, _ = cv2.findContours(edge_map(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if area < min_area_ratio * image_area:
            return None
        if area <= max_area_ratio * image_area:
            return contour
    return None


def background_foreground(image: np.ndarray, band: float = 0.06, work_side: int = 320,
                          bins: tuple[int, int, int] = (8, 16, 16), ratio_threshold: float = 0.6) -> np.ndarray:
    """Foreground mask (at ``work_side`` scale) from colour back-projection of the photo's border.

    Each pixel's colour is binned in LAB space. A bin's *border ratio* is its
    share of the border band divided by its share of the whole photo:
    background colours are over-represented in the border (ratio >= 1), the
    note's colours are under-represented (it is mostly in the middle), even
    when the note touches an edge. Pixels whose smoothed ratio is below
    ``ratio_threshold`` are foreground; morphology removes specks and fills gaps.
    """
    small = limit_size(image, work_side)
    h, w = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    b = max(2, int(band * min(h, w)))
    border = np.zeros((h, w), bool)
    border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = True
    index = [(lab[..., c].astype(np.int32) * n) // 256 for c, n in enumerate(bins)]
    colour_bin = (index[0] * bins[1] + index[1]) * bins[2] + index[2]
    n_bins = int(np.prod(bins))
    in_border = np.bincount(colour_bin[border], minlength=n_bins).astype(np.float32)
    everywhere = np.bincount(colour_bin.ravel(), minlength=n_bins).astype(np.float32)
    ratio = (in_border / in_border.sum()) / (everywhere / everywhere.sum() + 1e-9)
    ratio_map = cv2.blur(ratio[colour_bin].astype(np.float32), (7, 7))
    foreground = (ratio_map < ratio_threshold).astype(np.uint8) * 255
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))


def backprojection_corners(image: np.ndarray, foreground: np.ndarray, min_area: float = 0.08,
                           max_area: float = 0.92, min_rectangularity: float = 0.5) -> np.ndarray | None:
    """Corners of the largest foreground region if it looks like a note (size and rectangular shape)."""
    h, w = foreground.shape
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    rect = cv2.minAreaRect(contour)
    rect_area = rect[1][0] * rect[1][1]
    # Ragged regions (close-ups where the border is the note itself, white-on-white) are rejected.
    if not (min_area <= area / (h * w) <= max_area) or rect_area == 0 or area / rect_area < min_rectangularity:
        return None
    return order_corners(cv2.boxPoints(rect) * (image.shape[1] / w))


def locate_note(image: np.ndarray, with_foreground: bool = False) -> NoteLocation:
    """Find the note's four corners, trying edge outline, background removal, then edge box.

    Corners are None when the picture is already cropped to the note or no note was found;
    the whole picture is then used.
    """
    height, width = image.shape[:2]
    if max(height, width) / min(height, width) >= CROPPED_ASPECT:
        full = _full_size(background_foreground(image), image) if with_foreground else None
        return NoteLocation(None, "already cropped", full)
    contour = _largest_edge_contour(image)
    if contour is not None:
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            foreground = background_foreground(image) if with_foreground else None
            return NoteLocation(order_corners(approx), "edge outline", _full_size(foreground, image))
    foreground = background_foreground(image)
    corners = backprojection_corners(image, foreground)
    full = _full_size(foreground, image) if with_foreground else None
    if corners is not None:
        return NoteLocation(corners, "background removal", full)
    if contour is not None:
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        if cv2.contourArea(box) <= 0.85 * image.shape[0] * image.shape[1]:
            return NoteLocation(order_corners(box), "edge box", full)
    return NoteLocation(None, "not found", full)


def _full_size(mask: np.ndarray | None, image: np.ndarray) -> np.ndarray | None:
    if mask is None:
        return None
    return cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)


def find_note_corners(image: np.ndarray) -> np.ndarray | None:
    """The note's four corners, or None (then the whole photo is used)."""
    return locate_note(image).corners


def warp_note(image: np.ndarray, corners: np.ndarray, size: tuple[int, int] = NOTE_SIZE) -> np.ndarray:
    tl, tr, br, bl = corners
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if height > width:  # portrait outline: rotate the corner order so the long side is horizontal
        corners = np.roll(corners, -1, axis=0)
    out_w, out_h = size
    target = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.warpPerspective(image, matrix, (out_w, out_h))


def to_landscape(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if height > width else image


def apply_clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)


def prepare(
    image: np.ndarray, config: PreprocessConfig | None = None, return_stages: bool = False
):
    """Turn a BGR photo into a normalized, fixed-size landscape note image."""
    config = config or PreprocessConfig()
    stages: dict = {}
    image = limit_size(image)
    stages["input"] = image
    location = locate_note(image, with_foreground=return_stages) if config.detect_note else NoteLocation(None, "off")
    corners = location.corners
    if return_stages:
        stages["corners"] = corners  # None when the note wasn't found
        stages["method"] = location.method
        stages["edges"] = edge_map(image)
        if location.foreground is not None:
            stages["background"] = location.foreground
        outlined = image.copy()
        if corners is not None:
            cv2.polylines(outlined, [corners.astype(np.int32)], True, (0, 255, 0), 3)
        stages["detected"] = outlined
    if corners is not None:
        note = warp_note(image, corners, config.size)
    else:
        note = cv2.resize(to_landscape(image), config.size, interpolation=cv2.INTER_AREA)
    stages["warped"] = note

    if config.denoise == "gaussian":
        note = cv2.GaussianBlur(note, (3, 3), 0)
    elif config.denoise == "median":
        note = cv2.medianBlur(note, 3)
    elif config.denoise != "none":
        raise ValueError(f"Unknown denoise option: {config.denoise}")
    if config.clahe:
        note = apply_clahe(note)
    stages["normalized"] = note
    return (note, stages) if return_stages else note
