"""Generate fake 'banknote photos' to smoke-test the pipeline end to end."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

out = Path(sys.argv[1])
rng = np.random.default_rng(0)
classes = {("AAA", "10"): (40, 160, 60), ("AAA", "20"): (180, 80, 40), ("AAA", "50"): (60, 60, 190),
           ("BBB", "5"): (150, 150, 40), ("BBB", "100"): (120, 40, 140)}
group_rows = []
for (cur, den), color in classes.items():
    folder = out / cur / den
    folder.mkdir(parents=True, exist_ok=True)
    for note_id in range(8):
        base = np.clip(np.array(color) + rng.integers(-15, 15, 3), 0, 255)
        note = np.full((150, 300, 3), base, np.uint8)
        cv2.rectangle(note, (8, 8), (291, 141), (240, 240, 240), 3)
        cv2.putText(note, den, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        cv2.circle(note, (220 if cur == "AAA" else 90, 70), 35, (30, 30, 30), -1)
        for shot in range(4):
            bg = rng.integers(60, 200, (480, 640, 3)).astype(np.uint8)
            bg = cv2.GaussianBlur(bg, (31, 31), 0)
            photo_note = cv2.rotate(note, cv2.ROTATE_180) if rng.random() < 0.3 else note
            src = np.float32([[0, 0], [299, 0], [299, 149], [0, 149]])
            cx, cy, ang = float(320 + rng.integers(-60, 60)), float(240 + rng.integers(-40, 40)), float(rng.uniform(-25, 25))
            box = cv2.boxPoints(((cx, cy), (300 * 1.3, 150 * 1.3), ang)).astype(np.float32)
            box += rng.uniform(-12, 12, box.shape).astype(np.float32)
            from banknote_recognition.preprocess import order_corners
            matrix = cv2.getPerspectiveTransform(src, order_corners(box))
            warped = cv2.warpPerspective(photo_note, matrix, (640, 480))
            mask = cv2.warpPerspective(np.full((150, 300), 255, np.uint8), matrix, (640, 480))
            photo = np.where(mask[..., None] > 0, warped, bg)
            photo = cv2.convertScaleAbs(photo, alpha=rng.uniform(0.7, 1.2), beta=rng.uniform(-20, 20))
            name = f"note{note_id}_shot{shot}.jpg"
            cv2.imwrite(str(folder / name), photo)
            group_rows.append({"path": f"{cur}/{den}/{name}", "group": f"note{note_id}"})
with (out / "groups.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["path", "group"])
    w.writeheader()
    w.writerows(group_rows)
print("done", len(group_rows))
