"""Create a leakage-safe train/validation/test manifest.

Images are read from ``<data-dir>/<CURRENCY>/<DENOMINATION>/...``. Every image
gets a *group*, and a group never spans two splits. Groups come from, in order:

1. ``groups.csv`` in the data dir (columns ``path,group``; ``path`` relative to
   the data dir, forward slashes), e.g. capture sessions of a public dataset.
2. A note folder: an image at ``EGP/100/note3/photo.jpg`` belongs to group
   ``note3``. This is how your own photos are grouped (one folder per physical note).
3. Otherwise, near-duplicate detection: images of the same class whose
   difference hashes (dHash) differ in at most ``--max-hash-distance`` bits are
   merged into one group. This catches burst shots and resized copies, but not
   different photos of the same physical note.

Splitting is done per class: each class's groups are shuffled (with a seed
derived from the class name, so adding new classes never changes the split of
existing ones), then about ``--test-fraction`` of them go to test, about
``--val-fraction`` to validation (at least one group each), and the rest to
training. A class with fewer than 3 groups is used for training only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from banknote_recognition.preprocess import read_image
from banknote_recognition.validate_dataset import SUPPORTED_SUFFIXES

SPLITS = ("train", "val", "test")


def scan_dataset(data_dir: Path) -> list[dict[str, str]]:
    rows = []
    for currency_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for denomination_dir in sorted(p for p in currency_dir.iterdir() if p.is_dir()):
            for path in sorted(denomination_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                    inner = path.relative_to(denomination_dir).parts
                    rows.append({
                        "path": path.as_posix(),
                        "relpath": path.relative_to(data_dir).as_posix(),
                        "currency": currency_dir.name,
                        "denomination": denomination_dir.name,
                        "label": f"{currency_dir.name}_{denomination_dir.name}",
                        "folder_group": inner[0] if len(inner) > 1 else "",
                    })
    return rows


def dhash_bits(image: np.ndarray, size: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        self.parent[self.find(i)] = self.find(j)


def near_duplicate_groups(rows: list[dict[str, str]], indices: list[int], max_distance: int) -> dict[int, str]:
    by_label: dict[str, list[int]] = defaultdict(list)
    for i in indices:
        by_label[rows[i]["label"]].append(i)
    groups: dict[int, str] = {}
    for label, members in by_label.items():
        hashes = np.array([dhash_bits(read_image(rows[i]["path"])) for i in members])
        uf = UnionFind(len(members))
        for a in range(len(members)):
            distances = (hashes[a + 1:] != hashes[a]).sum(axis=1)
            for offset in np.flatnonzero(distances <= max_distance):
                uf.union(a, a + 1 + int(offset))
        for a, i in enumerate(members):
            groups[i] = f"{label}/auto{uf.find(a)}"
    return groups


def class_rng(seed: int, label: str) -> np.random.Generator:
    digest = hashlib.sha1(f"{seed}/{label}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def assign_splits(labels: np.ndarray, groups: np.ndarray, val_fraction: float, test_fraction: float,
                  seed: int) -> tuple[np.ndarray, list[str]]:
    split = np.full(len(labels), "train", dtype=object)
    warnings = []
    for label in sorted(set(labels)):
        members = labels == label
        class_groups = sorted(set(groups[members]))
        class_rng(seed, label).shuffle(class_groups)
        n = len(class_groups)
        if n < 3:
            warnings.append(f"{label}: only {n} group(s), so all go to training and this class is not evaluated")
            continue
        n_test = max(1, round(n * test_fraction))
        n_val = max(1, round(n * val_fraction))
        if n_test + n_val >= n:
            n_test = n_val = 1
        test_groups = set(class_groups[:n_test])
        val_groups = set(class_groups[n_test:n_test + n_val])
        for i in np.flatnonzero(members):
            if groups[i] in test_groups:
                split[i] = "test"
            elif groups[i] in val_groups:
                split[i] = "val"
    return split, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--groups-csv", type=Path, help="default: <data-dir>/groups.csv if it exists")
    parser.add_argument("--out", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--max-hash-distance", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ungrouped", action="store_true",
                        help="every image is its own group: a naive random split, only to show how copies inflate scores")
    args = parser.parse_args()

    rows = scan_dataset(args.data_dir)
    if not rows:
        print(f"No images found under {args.data_dir} (expected <CURRENCY>/<DENOMINATION>/<image>).")
        return 1

    groups: dict[int, str] = {}
    groups_csv = args.groups_csv or args.data_dir / "groups.csv"
    if args.ungrouped:
        groups = {i: f"{r['label']}/{r['relpath']}" for i, r in enumerate(rows)}
        print("Ungrouped: every image is its own group (naive random split)")
    elif groups_csv.exists():
        with groups_csv.open(newline="", encoding="utf-8") as stream:
            given = {r["path"].strip(): r["group"].strip() for r in csv.DictReader(stream)}
        groups.update({i: f"{r['label']}/{given[r['relpath']]}" for i, r in enumerate(rows) if r["relpath"] in given})
    from_csv = len(groups)
    for i, row in enumerate(rows):
        if i not in groups and row["folder_group"]:
            groups[i] = f"{row['label']}/{row['folder_group']}"
    from_folders = len(groups) - from_csv
    remaining = [i for i in range(len(rows)) if i not in groups]
    if remaining:
        groups.update(near_duplicate_groups(rows, remaining, args.max_hash_distance))
    if not args.ungrouped:
        print(f"Groups: {from_csv} images from {groups_csv.name}, {from_folders} from note folders, "
              f"{len(remaining)} by near-duplicate hashing")

    labels = np.array([r["label"] for r in rows])
    group_arr = np.array([groups[i] for i in range(len(rows))])
    split, warnings = assign_splits(labels, group_arr, args.val_fraction, args.test_fraction, args.seed)
    for name in SPLITS:
        mask = split == name
        assert not (set(group_arr[mask]) & set(group_arr[~mask])), "group leaked across splits"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "currency", "denomination", "group", "split"])
        writer.writeheader()
        for row, group, name in zip(rows, group_arr, split):
            writer.writerow({"path": row["path"], "label": row["label"], "currency": row["currency"],
                             "denomination": row["denomination"], "group": group, "split": name})

    counts = Counter(zip(labels, split))
    group_counts = {label: len(set(group_arr[labels == label])) for label in set(labels)}
    print(f"{len(rows)} images, {len(set(group_arr))} groups, {len(set(labels))} classes\n")
    print(f"{'class':<20}{'groups':>8}" + "".join(f"{s:>8}" for s in SPLITS))
    for label in sorted(set(labels)):
        print(f"{label:<20}{group_counts[label]:>8}" + "".join(f"{counts[(label, s)]:>8}" for s in SPLITS))
    for message in warnings:
        print(f"WARNING: {message}")
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
