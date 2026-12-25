import cv2
import numpy as np

from banknote_recognition.evaluate_photos import outline_iou
from banknote_recognition.features import extract, extract_all
from banknote_recognition.make_splits import assign_splits
from banknote_recognition.preprocess import NOTE_SIZE, background_foreground, find_note_corners, locate_note, prepare
from banknote_recognition.simulate_photos import FRAME, simulate
from banknote_recognition.train import joint_thresholds


def synthetic_photo(angle: float = 15.0) -> np.ndarray:
    photo = np.full((480, 640, 3), 40, np.uint8)
    box = cv2.boxPoints(((320.0, 240.0), (360.0, 180.0), angle)).astype(np.int32)
    cv2.fillConvexPoly(photo, box, (60, 170, 220))
    return photo


def test_note_is_found_and_warped_to_landscape():
    photo = synthetic_photo()
    assert find_note_corners(photo) is not None
    note = prepare(photo)
    assert note.shape == (NOTE_SIZE[1], NOTE_SIZE[0], 3)
    # The warped image should be almost entirely the note colour, not the background.
    assert note.mean() > 100


def test_note_on_grass_like_texture_is_found():
    # Noisy green texture defeats edge detection; colour back-projection must still find the note.
    rng = np.random.default_rng(0)
    photo = np.stack([rng.integers(0, 60, (480, 640)), rng.integers(80, 200, (480, 640)),
                      rng.integers(0, 60, (480, 640))], axis=-1).astype(np.uint8)
    box = cv2.boxPoints(((320.0, 240.0), (360.0, 180.0), 10.0)).astype(np.int32)
    cv2.fillConvexPoly(photo, box, (200, 190, 240))  # pale note
    location = locate_note(photo)
    assert location.corners is not None
    assert 0.8 < cv2.contourArea(location.corners) / (360 * 180) < 1.25
    foreground = cv2.resize(background_foreground(photo), (640, 480), interpolation=cv2.INTER_NEAREST)
    assert foreground[240, 320] == 255  # note centre is foreground
    assert foreground[10, 10] == 0 and foreground[470, 630] == 0  # grass corners are background


def test_already_cropped_image_is_resized():
    cropped = np.full((300, 150, 3), 200, np.uint8)  # portrait, no background
    assert find_note_corners(cropped) is None
    assert prepare(cropped).shape == (NOTE_SIZE[1], NOTE_SIZE[0], 3)


def test_banknote_shaped_picture_counts_as_cropped():
    # A tight crop of a textured note: its own border must not be mistaken for background.
    rng = np.random.default_rng(1)
    note = rng.integers(0, 255, (260, 614, 3)).astype(np.uint8)
    cv2.rectangle(note, (0, 0), (613, 259), (40, 90, 40), 12)  # dark printed border, like a US note
    location = locate_note(note)
    assert location.method == "already cropped" and location.corners is None
    # A camera-shaped photo (4:3) still goes through note localization.
    assert locate_note(synthetic_photo()).method != "already cropped"


def test_split_keeps_groups_together_and_is_stable():
    labels = np.array(["A"] * 50 + ["B"] * 30)
    groups = np.array([f"A/n{i // 10}" for i in range(50)] + [f"B/n{i // 10}" for i in range(30)])
    split, warnings = assign_splits(labels, groups, 0.2, 0.2, seed=42)
    assert not warnings
    for group in set(groups):
        assert len(set(split[groups == group])) == 1  # a group never spans two splits
    for label in "AB":
        assert set(split[labels == label]) == {"train", "val", "test"}
    # Adding a class must not change the existing classes' splits; a class with
    # fewer than 3 groups is training-only.
    labels2 = np.concatenate([labels, ["C"] * 10])
    groups2 = np.concatenate([groups, [f"C/n{i // 5}" for i in range(10)]])
    split2, warnings2 = assign_splits(labels2, groups2, 0.2, 0.2, seed=42)
    assert list(split2[:80]) == list(split)
    assert warnings2 and set(split2[80:]) == {"train"}


def test_joint_thresholds_answer_the_requested_share_together():
    rng = np.random.default_rng(2)
    inliers = rng.integers(0, 400, 1000).astype(float)
    distance = rng.uniform(0.8, 1.4, 1000)  # independent of inliers: the two checks reject different notes
    low, high = joint_thresholds(inliers, distance, 0.95)
    together = ((inliers >= low) & (distance <= high)).mean()
    assert 0.95 <= together < 0.96
    # Each check on its own at 95% would answer only about 0.95 * 0.95 = 90% here.
    separate = ((inliers >= np.quantile(inliers, 0.05)) & (distance <= np.quantile(distance, 0.95))).mean()
    assert separate < 0.92


def test_simulated_photo_note_is_found_where_it_was_placed():
    rng = np.random.default_rng(3)
    note = np.full((260, 614, 3), 225, np.uint8)
    cv2.rectangle(note, (0, 0), (613, 259), (60, 110, 60), 14)  # a note with a dark printed border
    cv2.circle(note, (300, 130), 80, (40, 40, 40), -1)
    photo, corners, _ = simulate(note, rng)
    assert photo.shape == (FRAME[1], FRAME[0], 3)
    location = locate_note(photo)
    assert location.method != "already cropped"  # a 4:3 camera frame goes through note localization
    assert outline_iou(location.corners, corners) > 0.8
    assert outline_iou(None, corners) == 0.0


def test_feature_lengths_are_fixed():
    note = prepare(synthetic_photo())
    sizes = {kind: len(vec) for kind, vec in extract_all(note).items()}
    assert sizes == {"hsv": 256, "hog": 3780, "lbp": 80}
    assert len(extract(note, ["hsv", "hog"])) == 256 + 3780
