"""Geometric verification of the classifier's best guesses with SIFT matching + RANSAC.

The VLAD classifier only looks at *which* local patterns occur. Verification
also checks *where*: for each of the classifier's top classes, the photo's
SIFT keypoints are matched against that class's most similar training photos
(Lowe's ratio test), and RANSAC fits a homography to the matches. Only matches
consistent with one geometric transformation of the note count ("inliers").
The class whose training photo shares the most inliers wins. A photo of an
unknown note gets almost no inliers, which is a strong "unknown" signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from banknote_recognition.bovw import rootsift


@dataclass
class Verification:
    label: str                   # class with the most inliers
    inliers: dict[str, int]      # best inlier count per checked class
    reference: int | None        # index of the best-matching training photo
    matches: list | None = None  # (query_xy, reference_xy, is_inlier) pairs for drawing


class GeometricVerifier:
    def __init__(self, labels, paths, keypoints_xy, descriptors, vlad, n_keypoints: int = 1000,
                 per_class: int = 5, top_classes: int = 3, ratio: float = 0.8, ransac_px: float = 8.0,
                 extra_vlad=None):
        self.labels = np.asarray(labels)
        self.paths = list(paths)  # training photos, so the app can show the best match
        self.xy = [np.asarray(x[:n_keypoints], np.float32) for x in keypoints_xy]
        self.descriptors = [np.asarray(d[:n_keypoints], np.uint8) for d in descriptors]
        self.vlad = np.asarray(vlad, np.float16)  # L2-normalized; float16 halves the size
        # More training images (simulated phone photos) for the distance check only, not as match references.
        self.extra_vlad = None if extra_vlad is None or len(extra_vlad) == 0 else np.asarray(extra_vlad, np.float16)
        self.n_keypoints, self.per_class, self.top_classes = n_keypoints, per_class, top_classes
        self.ratio, self.ransac_px = ratio, ransac_px

    def novelty_distance(self, vlad_vector: np.ndarray) -> float:
        """Euclidean distance to the nearest training image (vectors are unit length)."""
        cosine = float((self.vlad.astype(np.float32) @ vlad_vector).max())
        extra = getattr(self, "extra_vlad", None)  # absent in bundles saved before it existed
        if extra is not None:
            cosine = max(cosine, float((extra.astype(np.float32) @ vlad_vector).max()))
        return float(np.sqrt(max(0.0, 2.0 - 2.0 * cosine)))

    def _inliers(self, query_xy, query_desc, ref: int, keep_matches: bool):
        ref_desc = rootsift(self.descriptors[ref])
        if len(query_desc) < 2 or len(ref_desc) < 2:
            return 0, None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(query_desc, ref_desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        if len(good) < 8:
            return 0, None
        src = query_xy[[g.queryIdx for g in good]]
        dst = self.xy[ref][[g.trainIdx for g in good]]
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_px)
        if mask is None:
            return 0, None
        mask = mask.ravel().astype(bool)
        return int(mask.sum()), (list(zip(src, dst, mask)) if keep_matches else None)

    def verify(self, query_xy, query_raw, vlad_vector, class_scores: dict[str, float],
               keep_matches: bool = False) -> Verification:
        """Check the top classes by classifier score; return the class with the most RANSAC inliers."""
        query_xy = np.asarray(query_xy[:self.n_keypoints], np.float32)
        query_desc = rootsift(np.asarray(query_raw[:self.n_keypoints]))
        similarity = self.vlad.astype(np.float32) @ vlad_vector
        best = {"inliers": -1, "label": None, "ref": None, "matches": None}
        inliers: dict[str, int] = {}
        for label in sorted(class_scores, key=class_scores.get, reverse=True)[:self.top_classes]:
            members = np.flatnonzero(self.labels == label)
            candidates = members[np.argsort(-similarity[members])[:self.per_class]]
            inliers[label] = 0
            for ref in candidates:
                count, matches = self._inliers(query_xy, query_desc, ref, keep_matches)
                if count > inliers[label]:
                    inliers[label] = count
                if count > best["inliers"]:
                    best = {"inliers": count, "label": label, "ref": int(ref), "matches": matches}
        if best["inliers"] <= 0:  # nothing matched at all: keep the classifier's choice
            top = max(class_scores, key=class_scores.get)
            return Verification(top, inliers, None, None)
        return Verification(best["label"], inliers, best["ref"], best["matches"])
