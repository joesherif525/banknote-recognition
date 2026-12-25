"""Local SIFT features and two ways to summarize them: bag of visual words (BoVW) and VLAD.

Global features (colour histogram, HOG) assume the whole note is visible and
laid out the same way. SIFT keypoints are local, scale- and rotation-invariant,
so they still match on close-ups, folded or partly covered notes.

1. Locate the note (``preprocess.locate_note``), cut out its bounding box at
   full resolution and detect up to ``max_keypoints`` SIFT keypoints on a
   CLAHE-equalized grayscale image, only inside the note's outline when it
   was found, so that background texture (grass, table grain) cannot dominate.
2. Convert descriptors to RootSIFT (L1 normalize, square root).
3. Learn k-means centres on *training* descriptors only, then describe each image by
   - BoVW: the normalized histogram of nearest visual words (Hellinger), or
   - VLAD: for every centre, the sum of residuals (descriptor - centre) of the
     descriptors assigned to it; intra-normalized, power-normalized and L2
     normalized. VLAD keeps *how* descriptors differ from each centre, not just
     how many there are, so it is far more discriminative per centre.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from banknote_recognition.preprocess import limit_size, locate_note

MAX_KEYPOINTS = 1500
MAX_SIDE = 800


def sift_raw(image: np.ndarray, max_keypoints: int = MAX_KEYPOINTS, max_side: int = MAX_SIDE):
    """Return (image the keypoints are on, keypoints, raw uint8 descriptors), strongest keypoints first.

    The note is located at the same working size as ``preprocess.prepare``.
    When it is found, SIFT runs on the note's bounding box (plus a small
    margin), cut from the full-resolution photo and scaled to ``max_side``, and
    only inside the note's outline. A note that fills only part of a phone
    photo thus keeps as much detail as a picture cropped to the note.
    """
    work = limit_size(image)
    corners = locate_note(work).corners
    if corners is not None:
        corners = corners * (image.shape[1] / work.shape[1])
        margin = 0.03 * float(np.ptp(corners, axis=0).max())
        x0, y0 = np.maximum(np.floor(corners.min(axis=0) - margin), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(corners.max(axis=0) + margin), [image.shape[1], image.shape[0]]).astype(int)
        image, corners = image[y0:y1, x0:x1], corners - np.array([x0, y0], np.float32)
    full_width = image.shape[1]
    image = limit_size(image, max_side)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    mask = None
    if corners is not None:
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(corners * (image.shape[1] / full_width)).astype(np.int32), 255)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=max_keypoints).detectAndCompute(gray, mask)
    if descriptors is None:
        return image, (), np.zeros((0, 128), np.uint8)
    order = np.argsort([-k.response for k in keypoints])
    keypoints = tuple(keypoints[i] for i in order)
    return image, keypoints, np.clip(np.round(descriptors[order]), 0, 255).astype(np.uint8)


def rootsift(descriptors: np.ndarray) -> np.ndarray:
    d = descriptors.astype(np.float32)
    d /= d.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(d)


def sift_keypoints(image: np.ndarray, max_keypoints: int = MAX_KEYPOINTS, max_side: int = MAX_SIDE):
    """Return (downscaled image, keypoints, RootSIFT descriptors)."""
    small, keypoints, raw = sift_raw(image, max_keypoints, max_side)
    return small, keypoints, rootsift(raw)


def sift_descriptors(image: np.ndarray, max_keypoints: int = MAX_KEYPOINTS, max_side: int = MAX_SIDE) -> np.ndarray:
    return sift_keypoints(image, max_keypoints, max_side)[2]


def draw_keypoints(image: np.ndarray, keypoints) -> np.ndarray:
    """Draw keypoints as circles whose size is the keypoint scale and whose line is its orientation."""
    return cv2.drawKeypoints(image, keypoints, None, color=(0, 220, 255),
                             flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


def sample_descriptors(raw_sets: list[np.ndarray], per_image: int = 150, seed: int = 42) -> np.ndarray:
    """RootSIFT descriptors sampled from each training image, for fitting k-means."""
    rng = np.random.default_rng(seed)
    return np.vstack([rootsift(d[rng.choice(len(d), min(per_image, len(d)), replace=False)])
                      for d in raw_sets if len(d)])


def _kmeans(n_clusters: int, seed: int, sample: np.ndarray) -> MiniBatchKMeans:
    return MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, batch_size=8192).fit(sample)


class Vocabulary:
    """Bag of visual words."""

    def __init__(self, n_words: int = 400, seed: int = 42):
        self.n_words = n_words
        self.seed = seed
        self.kmeans: MiniBatchKMeans | None = None

    def fit(self, sample: np.ndarray) -> "Vocabulary":
        self.kmeans = _kmeans(self.n_words, self.seed, sample)
        return self

    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        hist = np.zeros(self.n_words, np.float32)
        if len(descriptors):
            hist += np.bincount(self.kmeans.predict(descriptors), minlength=self.n_words)
            hist /= hist.sum()
        return np.sqrt(hist)


class VladEncoder:
    """Vector of Locally Aggregated Descriptors."""

    def __init__(self, n_centres: int = 128, seed: int = 42):
        self.n_centres = n_centres
        self.seed = seed
        self.kmeans: MiniBatchKMeans | None = None

    def fit(self, sample: np.ndarray) -> "VladEncoder":
        self.kmeans = _kmeans(self.n_centres, self.seed, sample)
        return self

    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        centres = self.kmeans.cluster_centers_
        vlad = np.zeros(centres.shape, np.float32)
        if len(descriptors):
            nearest = self.kmeans.predict(descriptors)
            np.add.at(vlad, nearest, descriptors - centres[nearest])
            vlad /= np.linalg.norm(vlad, axis=1, keepdims=True) + 1e-12  # intra-normalization
        vlad = vlad.ravel()
        vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))  # power normalization
        return vlad / (np.linalg.norm(vlad) + 1e-12)
