"""Read-only checks for the project's folder-labeled image dataset."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path


SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(data_dir: Path, min_per_class: int = 10) -> int:
    """Print a summary; return 1 if no valid labeled images were found."""
    try:
        import cv2
    except ImportError:
        print("OpenCV is required to inspect image readability. Install the project dependencies first.")
        return 2

    if not data_dir.exists():
        print(f"Dataset folder does not exist: {data_dir}")
        return 1

    class_counts: dict[str, int] = defaultdict(int)
    class_sizes: dict[str, list[tuple[int, int]]] = defaultdict(list)
    hashes: dict[str, list[Path]] = defaultdict(list)
    problems: list[str] = []
    image_count = 0

    # Currency and denomination directory names form the label, while the
    # image's parent path is never changed by this validator.
    for currency_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        denomination_dirs = sorted(p for p in currency_dir.iterdir() if p.is_dir())
        for denomination_dir in denomination_dirs:
            class_name = f"{currency_dir.name}_{denomination_dir.name}"
            candidates = sorted(
                p for p in denomination_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            )
            if not candidates:
                problems.append(f"Empty class folder: {currency_dir.name}/{denomination_dir.name}")
            for image_path in candidates:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    problems.append(f"Unreadable image: {image_path}")
                    continue
                height, width = image.shape[:2]
                if width < 32 or height < 32:
                    problems.append(f"Very small image ({width}x{height}): {image_path}")
                class_counts[class_name] += 1
                class_sizes[class_name].append((width, height))
                hashes[sha256_file(image_path)].append(image_path)
                image_count += 1

    print(f"Dataset root: {data_dir.resolve()}")
    print(f"Readable images: {image_count}")
    print(f"Classes: {len(class_counts)}")
    print("\nClass counts:")
    for class_name in sorted(class_counts):
        dims = class_sizes[class_name]
        widths = [size[0] for size in dims]
        heights = [size[1] for size in dims]
        print(
            f"  {class_name}: {class_counts[class_name]} images; "
            f"size range {min(widths)}x{min(heights)} to {max(widths)}x{max(heights)}"
        )
        if class_counts[class_name] < min_per_class:
            problems.append(
                f"Small class: {class_name} has {class_counts[class_name]} image(s); "
                f"recommended minimum is {min_per_class} for initial review"
            )

    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    if duplicates:
        print(f"\nExact duplicate groups: {len(duplicates)}")
        for paths in duplicates:
            print("  " + " | ".join(str(path) for path in paths))

    if problems:
        print(f"\nItems to review ({len(problems)}):")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("\nNo basic validation issues found.")

    print("\nReminder: folder labels and exact duplicates do not identify near-duplicate photos.")
    print("For evaluation, keep photos of the same physical note/capture session in one split group.")
    return 0 if image_count else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--min-per-class", type=int, default=10,
        help="warn when a class contains fewer images (default: 10)",
    )
    args = parser.parse_args()
    if args.min_per_class < 1:
        parser.error("--min-per-class must be at least 1")
    return validate_dataset(args.data_dir, args.min_per_class)


if __name__ == "__main__":
    raise SystemExit(main())
