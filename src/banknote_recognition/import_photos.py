"""Import your own phone photos into data/raw.

Expected input (see docs/egyptian_photos.md):

    data/incoming/<CURRENCY>/<DENOMINATION>/<NOTE>/<photo files>

with one NOTE folder per physical banknote. The NOTE folder becomes the split
group, so all photos of one note always land in the same split.

Each photo is turned upright using its EXIF orientation tag, downscaled so its
longest side is at most --max-side pixels (the public dataset is 1024x1024),
and saved as JPEG to data/raw/<CURRENCY>/<DENOMINATION>/<NOTE>/. Originals are
never modified. Photos already imported are skipped, so it is safe to re-run
after adding more photos.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def import_photo(source: Path, target: Path, max_side: int) -> None:
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, "JPEG", quality=92)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("data/incoming"))
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--min-notes", type=int, default=3, help="warn below this many notes per denomination")
    parser.add_argument("--min-photos", type=int, default=10, help="warn below this many photos per note")
    args = parser.parse_args()

    if not args.source.exists():
        print(f"Nothing to import: {args.source} does not exist. See docs/egyptian_photos.md.")
        return 1

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    imported = skipped = 0
    problems: list[str] = []
    for currency_dir in sorted(p for p in args.source.iterdir() if p.is_dir()):
        for denomination_dir in sorted(p for p in currency_dir.iterdir() if p.is_dir()):
            label = f"{currency_dir.name}/{denomination_dir.name}"
            for loose in sorted(p for p in denomination_dir.iterdir() if p.is_file()):
                problems.append(f"Not imported (put it inside a note folder): {loose}")
            for note_dir in sorted(p for p in denomination_dir.iterdir() if p.is_dir()):
                for photo in sorted(p for p in note_dir.rglob("*") if p.is_file()):
                    if photo.suffix.lower() not in SUPPORTED:
                        hint = " (HEIC: set the camera to JPEG / 'Most Compatible')" if photo.suffix.lower() in {".heic", ".heif"} else ""
                        problems.append(f"Unsupported file type{hint}: {photo}")
                        continue
                    target = args.dest / currency_dir.name / denomination_dir.name / note_dir.name / f"{note_dir.name}_{photo.stem}.jpg"
                    counts[label][note_dir.name] += 1
                    if target.exists():
                        skipped += 1
                        continue
                    try:
                        import_photo(photo, target, args.max_side)
                        imported += 1
                    except Exception as error:  # unreadable or corrupt file: report and continue
                        counts[label][note_dir.name] -= 1
                        problems.append(f"Could not read {photo}: {error}")

    print(f"Imported {imported} photos into {args.dest}; {skipped} were already there.\n")
    print(f"{'denomination':<22}{'notes':>6}  photos per note")
    for label in sorted(counts):
        notes = counts[label]
        print(f"{label:<22}{len(notes):>6}  " + ", ".join(f"{n}={c}" for n, c in sorted(notes.items())))
        if len(notes) < args.min_notes:
            problems.append(f"{label}: only {len(notes)} note(s); at least {args.min_notes} are needed to test on an unseen note")
        for note, count in sorted(notes.items()):
            if count < args.min_photos:
                problems.append(f"{label}/{note}: only {count} photo(s); aim for 20")
    if problems:
        print(f"\nItems to review ({len(problems)}):")
        for problem in problems:
            print(f"  - {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
