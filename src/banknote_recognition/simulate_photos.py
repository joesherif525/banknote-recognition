"""Make simulated phone photos from the dataset's pictures.

The dataset's pictures are flat, tightly cropped web images, but the app is
used by pointing a camera at a note lying on something. This script turns each
picture that shows a whole note (at least ``CROPPED_ASPECT`` times as wide as
tall; close-ups are skipped) into a simulated camera photo:

- a 1280x960 (4:3) frame with a generated background: plain table, wood grain,
  fabric weave, grass-like texture or cloudy marble;
- the note at 40-75% of the frame width, rotated (mostly near 0 or 180 degrees,
  sometimes any angle), with a random perspective tilt and a soft shadow;
- uneven lighting, a colour cast, brightness/contrast changes, optional blur,
  sensor noise and JPEG compression.

Each split gets its own photos, from its own pictures and with its own random
seed, in ``<out>/<split>/<currency>/<value>/``: train.py adds the train photos
to training and the val photos to setting the "unknown" cut-offs, and scores
the test photos separately. A test photo therefore shows a note the model
never saw. The note's true corners are written to ``<out>/photos.csv``, so
note localization can be measured as well as recognition.

Re-run this after make_splits: train.py refuses photos whose split no longer
matches the manifest.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from banknote_recognition.preprocess import CROPPED_ASPECT, read_image

FRAME = (1280, 960)  # width, height
BACKGROUNDS = ("plain", "wood", "fabric", "grass", "marble")


def smooth_noise(rng: np.random.Generator, shape: tuple[int, int], scale: int) -> np.ndarray:
    """Low-frequency noise in [0, 1]: random values on a coarse grid, smoothly enlarged."""
    h, w = shape
    coarse = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    big = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    big -= big.min()
    return big / (big.max() + 1e-6)


def background(kind: str, rng: np.random.Generator) -> np.ndarray:
    w, h = FRAME
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "plain":
        colour = np.array([(200, 210, 215), (60, 90, 120), (40, 40, 40), (235, 235, 230), (150, 110, 70),
                           (90, 70, 50), (130, 130, 135)][rng.integers(7)], np.float32)
        image = colour * (0.85 + 0.3 * smooth_noise(rng, (h, w), 160))[..., None]
    elif kind == "wood":
        angle = rng.uniform(0, np.pi)
        u = xx * np.cos(angle) + yy * np.sin(angle)
        warp = smooth_noise(rng, (h, w), 120) * rng.uniform(20, 60)
        grain = 0.5 + 0.5 * np.sin((u + warp) / rng.uniform(4, 12))
        light = np.array([(70, 130, 190), (50, 90, 140), (90, 150, 200)][rng.integers(3)], np.float32)
        image = light * (0.7 + 0.3 * grain)[..., None]
    elif kind == "fabric":
        period = rng.uniform(3, 8)
        weave = 0.5 + 0.25 * (np.sin(xx / period) + np.sin(yy / period))
        colour = rng.uniform(40, 220, 3).astype(np.float32)
        image = colour * (0.75 + 0.25 * weave)[..., None]
    elif kind == "grass":
        base = np.array([40, 140, 60], np.float32) if rng.random() < 0.6 else rng.uniform(30, 200, 3).astype(np.float32)
        noise = rng.normal(0, 35, (h, w, 3)).astype(np.float32)
        image = base + cv2.GaussianBlur(noise, (3, 3), 0)
    else:  # marble
        clouds = sum(smooth_noise(rng, (h, w), s) / i for i, s in enumerate((200, 60, 15), start=1))
        image = (np.full(3, rng.uniform(150, 240), np.float32) * (0.75 + 0.15 * clouds)[..., None])
    return image


def place_note(note: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Target corners (tl, tr, br, bl of the note) inside the frame."""
    w, h = FRAME
    nh, nw = note.shape[:2]
    for _ in range(100):
        width = rng.uniform(0.40, 0.75) * w
        height = width * nh / nw
        r = rng.random()
        angle = rng.uniform(0, 360) if r < 0.15 else (180 if r < 0.40 else 0) + rng.uniform(-25, 25)
        theta = np.deg2rad(angle)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32)
        box = np.array([[-width / 2, -height / 2], [width / 2, -height / 2], [width / 2, height / 2],
                        [-width / 2, height / 2]], np.float32) @ rot.T
        box += rng.uniform(-0.06, 0.06, (4, 2)).astype(np.float32) * width  # perspective tilt
        centre = np.array([rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h], np.float32)
        box += centre
        margin = 0.03 * w
        if box[:, 0].min() > margin and box[:, 0].max() < w - margin and box[:, 1].min() > margin \
                and box[:, 1].max() < h - margin:
            return box
    raise RuntimeError("could not place the note")


def simulate(note: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (photo, true corners, background kind)."""
    w, h = FRAME
    kind = BACKGROUNDS[rng.integers(len(BACKGROUNDS))]
    frame = background(kind, rng)
    corners = place_note(note, rng)
    nh, nw = note.shape[:2]
    source = np.array([[0, 0], [nw - 1, 0], [nw - 1, nh - 1], [0, nh - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(source, corners)
    warped = cv2.warpPerspective(note, matrix, FRAME, flags=cv2.INTER_AREA).astype(np.float32)
    mask = cv2.warpPerspective(np.full((nh, nw), 1, np.float32), matrix, FRAME)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None]  # anti-aliased edge
    shadow = cv2.GaussianBlur(np.roll(mask[..., 0], (int(rng.integers(4, 14)), int(rng.integers(4, 14))), (0, 1)),
                              (31, 31), 0)[..., None]
    frame = frame * (1 - 0.35 * shadow)
    photo = frame * (1 - mask) + warped * mask

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    direction = rng.uniform(0, 2 * np.pi)
    ramp = (xx / w - 0.5) * np.cos(direction) + (yy / h - 0.5) * np.sin(direction)
    photo *= (1 + rng.uniform(0.1, 0.4) * ramp)[..., None]  # uneven lighting
    photo *= rng.uniform(0.9, 1.1, 3).astype(np.float32)  # colour cast (white balance)
    photo = photo * rng.uniform(0.8, 1.15) + rng.uniform(-20, 20)  # exposure and contrast
    if rng.random() < 0.5:
        photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.6, 1.6))  # focus blur
    photo += rng.normal(0, rng.uniform(2, 6), photo.shape).astype(np.float32)  # sensor noise
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 93))])
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR), corners, kind


SPLITS = ("train", "val", "test")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/simulated_photos"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    records, skipped, written = [], 0, 0
    wanted: set[Path] = set()
    for index, split in enumerate(SPLITS):
        rng = np.random.default_rng([args.seed, index])  # each split its own random stream
        for row in (r for r in rows if r["split"] == split):
            note = read_image(row["path"])
            if max(note.shape[:2]) / min(note.shape[:2]) < CROPPED_ASPECT:
                skipped += 1  # a close-up or a picture with background: not a whole, cropped note
                continue
            if note.shape[0] > note.shape[1]:
                note = cv2.rotate(note, cv2.ROTATE_90_COUNTERCLOCKWISE)
            photo, corners, kind = simulate(note, rng)
            target = args.out / split / row["currency"] / row["denomination"] / f"{Path(row['path']).stem}_photo.jpg"
            wanted.add(target.resolve())
            jpeg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            if not (target.exists() and target.read_bytes() == jpeg):  # unchanged files keep their cache entries
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(jpeg)
                written += 1
            records.append({"path": target.as_posix(), "source": row["path"], "label": row["label"],
                            "split": split, "background": kind,
                            "corners": " ".join(f"{v:.1f}" for v in corners.ravel())})
    stale = [p for p in args.out.rglob("*.jpg") if p.resolve() not in wanted]
    for path in stale:
        path.unlink()
    with (args.out / "photos.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    counts = ", ".join(f"{s} {sum(r['split'] == s for r in records)}" for s in SPLITS)
    print(f"{len(records)} simulated photos in {args.out} ({counts}; {written} written, {len(stale)} old removed); "
          f"{skipped} close-ups skipped. True note corners: {args.out / 'photos.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
