"""Import the Kaggle "USD Bill Classification Dataset" into data/raw/USD/<value>/.

Source: Aishwarya Hiremath, "USD Bill Classification Dataset", Kaggle
(kaggle.com/datasets/aishwaryatechie/usd-bill-classification-dataset), MIT
license as stated by the uploader. The images were collected from Google
Images and cropped to the note by the uploader; their original sources are
not listed. Six folders: 1, 2 (spelt "2 Doolar"), 5, 10, 50 and 100 dollars
(no $20), plus a "Test Set" folder with one "<N>_Dollar_Bill.jpg" per value.

Images are read straight from the downloaded zip (nothing is extracted):

1. Decode, turn upright using the EXIF tag, skip unreadable images and images
   whose shorter side is below --min-side pixels.
2. Find copies of the same picture. Web-scraped datasets contain the same
   photo several times (re-uploads, resized or re-compressed copies). Two
   images count as copies when a 256-bit difference hash (dHash, 16x16 grid)
   differs in at most --max-dhash bits *and* their 32x32 grayscale thumbnails
   correlate at --min-ncc or more. Measured on this dataset: the usual 64-bit
   hashes cannot tell "same picture" from "same note design" (512 pairs of
   *different* denominations within 4 bits, because every US note has the
   same layout), while this rule finds 1,616 pairs and none across
   denominations. Copies are chained (if A~B and B~C, all three are one group).
3. Label fixes from --fixes (data/usd_label_fixes.csv): pictures filed under
   the wrong denomination are relabelled, and pictures that are not real notes
   are dropped. A fix applies to every copy of the picture. The list comes from
   an out-of-fold check of every label (each picture classified by a model
   that never saw it; disagreements were inspected by eye).
4. A picture that appears under two different denominations is mislabelled
   somewhere, so all its copies are dropped. Of the other pictures, at most
   --max-copies copies are kept (the largest ones). The uploader added up to
   138 colour-tinted copies of some pictures; kept, they would make a few
   pictures dominate the test set, and SIFT (on grayscale) learns nothing from
   the tint.
5. Kept copies share a group in data/raw/groups.csv, so make_splits never
   puts copies of one picture in both training and test.
6. Images are shrunk to at most --max-side pixels and saved as JPEG. With
   --replace, files whose content is unchanged are left untouched, so the
   feature caches (keyed by file name, size and time) stay valid for them.

A per-image log is written to data/raw/import_log.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageOps

from banknote_recognition.make_splits import UnionFind

DEFAULT_ZIP = Path("data/external/usd/usd-bill-classification-dataset.zip")
DEFAULT_FIXES = Path("data/usd_label_fixes.csv")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}
FOLDER = re.compile(r"^(\d+)\s*do+l+a+rs?$", re.IGNORECASE)  # "1 Dollar", ..., and the misspelt "2 Doolar"
FILENAME = re.compile(r"^(\d+)_dollar_bill$", re.IGNORECASE)  # the "Test Set" folder: one "<N>_Dollar_Bill.jpg" each


def dhash256(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def thumbnail(gray: np.ndarray) -> np.ndarray:
    """32x32 thumbnail scaled to zero mean, unit variance: the dot product / 1024 is the correlation."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (small - small.mean()) / (small.std() + 1e-6)


def decode(data: bytes) -> np.ndarray | None:
    """Return an upright BGR image, or None if the bytes are not a readable image."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            image.seek(0)  # first frame of animated GIF/WebP
            rgb = np.asarray(image.convert("RGB"))
    except Exception:  # noqa: BLE001 - any decoding failure means "skip this file"
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    parser.add_argument("--min-side", type=int, default=100)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--max-dhash", type=int, default=30, help="max differing bits of the 256-bit dHash")
    parser.add_argument("--min-ncc", type=float, default=0.95, help="min correlation of 32x32 thumbnails")
    parser.add_argument("--max-copies", type=int, default=1, help="copies kept of each distinct picture")
    parser.add_argument("--fixes", type=Path, default=DEFAULT_FIXES,
                        help="CSV of label fixes: source (path in the zip), value (new denomination or 'drop'), reason")
    parser.add_argument("--replace", action="store_true", help="replace an earlier import in <dest>/USD")
    parser.add_argument("--dry-run", action="store_true", help="report what would be imported, write nothing")
    args = parser.parse_args()

    if not args.zip.exists():
        print(f"{args.zip} not found. Download the dataset zip from Kaggle first.")
        return 1
    existing = args.dest / "USD"
    if not args.dry_run and existing.exists() and any(existing.iterdir()) and not args.replace:
        print(f"{existing} already has images. Use --replace to import again over them.")
        return 1
    fixes = {}
    if args.fixes and args.fixes.exists():
        with args.fixes.open(newline="", encoding="utf-8") as stream:
            fixes = {row["source"]: (row["value"].strip(), row["reason"]) for row in csv.DictReader(stream)}

    records = []  # one per image entry: name, value, md5, hashes, image (shrunk)
    log = []
    with zipfile.ZipFile(args.zip) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename)
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                log.append({"source": info.filename, "status": "skipped", "reason": "not an image file"})
                continue
            match = next((FOLDER.match(part) for part in path.parts[:-1] if FOLDER.match(part)), None)
            match = match or FILENAME.match(path.stem)
            if match is None:
                log.append({"source": info.filename, "status": "skipped",
                            "reason": "denomination unknown (not in a '<N> Dollar' folder)"})
                continue
            data = archive.read(info)
            image = decode(data)
            if image is None:
                log.append({"source": info.filename, "status": "skipped", "reason": "unreadable"})
                continue
            if min(image.shape[:2]) < args.min_side:
                log.append({"source": info.filename, "status": "skipped",
                            "reason": f"too small ({image.shape[1]}x{image.shape[0]})"})
                continue
            original_pixels = image.shape[0] * image.shape[1]
            scale = args.max_side / max(image.shape[:2])
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])  # keep it compressed in memory
            if not ok:
                log.append({"source": info.filename, "status": "skipped", "reason": "could not re-encode"})
                continue
            records.append({"source": info.filename, "value": match.group(1), "md5": hashlib.md5(data).hexdigest(),
                            "dhash": dhash256(gray), "thumb": thumbnail(gray), "jpeg": jpeg.tobytes(),
                            "pixels": original_pixels})

    # Copies of the same picture, across all denominations.
    n = len(records)
    d = np.array([r["dhash"] for r in records])
    t = np.array([r["thumb"] for r in records])
    uf = UnionFind(n)
    for i in range(n):
        near = np.flatnonzero(((d[i + 1:] != d[i]).sum(1) <= args.max_dhash)
                              & (t[i + 1:] @ t[i] / t.shape[1] >= args.min_ncc))
        for j in near:
            uf.union(i, i + 1 + int(j))
    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    keep, groups = [], {}
    conflicts = extra = fixed_drop = relabelled = 0
    applied: set[str] = set()
    for root, members in clusters.items():
        fixed = [fixes[records[i]["source"]] for i in members if records[i]["source"] in fixes]
        if fixed:
            applied.update(records[i]["source"] for i in members if records[i]["source"] in fixes)
            value, reason = fixed[0]
            if value.lower() == "drop":
                fixed_drop += len(members)
                for i in members:
                    log.append({"source": records[i]["source"], "status": "dropped", "reason": f"label fix: {reason}"})
                continue
            for i in members:
                if records[i]["value"] != value:
                    records[i]["fix"] = f"relabelled ${records[i]['value']} -> ${value}: {reason}"
                    records[i]["value"] = value
                    relabelled += 1
        values = {records[i]["value"] for i in members}
        if len(values) > 1:
            conflicts += len(members)
            for i in members:
                log.append({"source": records[i]["source"], "status": "dropped",
                            "reason": "same picture under several denominations: " + ", ".join(sorted(values))})
            continue
        kept_md5: set[str] = set()
        for i in sorted(members, key=lambda i: (-records[i]["pixels"], records[i]["source"])):  # largest first
            if len(kept_md5) < args.max_copies and records[i]["md5"] not in kept_md5:
                kept_md5.add(records[i]["md5"])
                keep.append(i)
                groups[i] = f"pic{root:05d}"
            else:
                extra += 1
                log.append({"source": records[i]["source"], "status": "dropped",
                            "reason": f"extra copy of a picture ({len(members)} copies, kept {args.max_copies})"})

    # Write images, groups and the log.
    counters = Counter()
    group_rows = []
    written = unchanged = 0
    wanted: set[Path] = set()
    keep.sort(key=lambda i: (int(records[i]["value"]), records[i]["source"]))
    for i in keep:
        record = records[i]
        counters[record["value"]] += 1
        relpath = f"USD/{record['value']}/usd{record['value']}_{counters[record['value']]:04d}.jpg"
        size = len(clusters[uf.find(i)])
        notes = [f"{size} copies of this picture"] if size > 1 else []
        notes += [record["fix"]] if "fix" in record else []
        log.append({"source": record["source"], "status": "imported", "dest": relpath, "group": groups[i],
                    "reason": "; ".join(notes)})
        group_rows.append({"path": relpath, "group": groups[i]})
        if not args.dry_run:
            target = args.dest / relpath
            wanted.add(target.resolve())
            if target.exists() and target.read_bytes() == record["jpeg"]:
                unchanged += 1  # keep its modification time, so cached features stay valid
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(record["jpeg"])
            written += 1

    stale = []
    if not args.dry_run and existing.exists():
        stale = [p for p in existing.rglob("*") if p.is_file() and p.resolve() not in wanted]
        for path in stale:
            path.unlink()
        for folder in sorted((p for p in existing.rglob("*") if p.is_dir()), reverse=True):
            if not any(folder.iterdir()):
                folder.rmdir()

    if not args.dry_run:
        with (args.dest / "groups.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "group"])
            writer.writeheader()
            writer.writerows(group_rows)
        with (args.dest / "import_log.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source", "status", "dest", "group", "reason"])
            writer.writeheader()
            writer.writerows(log)

    skipped = Counter(row["reason"].split(" (")[0] for row in log if row["status"] == "skipped")
    print(f"Read {n + sum(skipped.values())} files from {args.zip.name}; decoded {n} images.")
    for reason, count in skipped.items():
        print(f"  skipped {count}: {reason}")
    print(f"  label fixes from {args.fixes}: {relabelled} relabelled, {fixed_drop} dropped (not real notes)")
    for source in sorted(set(fixes) - applied):
        print(f"  WARNING: label fix not applied, picture not imported or not in the zip: {source}")
    print(f"  dropped {conflicts}: same picture under several denominations")
    print(f"  dropped {extra}: extra copies of a picture (at most {args.max_copies} kept, byte-identical never twice)")
    multi = Counter(len(m) for m in clusters.values() if len(m) > 1)
    print(f"  copies of one picture: {sum(c for size, c in multi.items())} pictures appear 2+ times "
          f"(largest: {max(multi) if multi else 1} copies)")
    print(f"\n{'value':>6}{'images':>8}{'pictures (groups)':>19}")
    for value in sorted(counters, key=int):
        pictures = len({groups[i] for i in keep if records[i]["value"] == value})
        print(f"{'$' + value:>6}{counters[value]:>8}{pictures:>19}")
    print("\n(dry run: nothing written)" if args.dry_run else
          f"\n{len(keep)} images in {args.dest / 'USD'} ({written} written, {unchanged} unchanged, "
          f"{len(stale)} old files removed); {args.dest / 'groups.csv'} and {args.dest / 'import_log.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
