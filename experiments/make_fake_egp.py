"""Build a fake data/incoming tree from the synthetic notes, plus edge cases."""
import shutil
import sys
from pathlib import Path

from PIL import Image

synth, incoming = Path(sys.argv[1]), Path(sys.argv[2])
for denom, source in (("5", "AAA/10"), ("100", "AAA/20")):
    for note in range(3):
        target = incoming / "EGP" / denom / f"note{note + 1}"
        target.mkdir(parents=True, exist_ok=True)
        for shot in range(4):
            shutil.copy(synth / source / f"note{note}_shot{shot}.jpg", target / f"IMG_{note}{shot}.jpg")
# A phone photo stored sideways with an EXIF "rotate 90" tag (orientation 6).
image = Image.open(synth / "AAA/20/note0_shot0.jpg")
exif = image.getexif()
exif[0x0112] = 6
image.save(incoming / "EGP/100/note1/IMG_exif.jpg", exif=exif)
# Edge cases: a HEIC file and a loose photo outside any note folder.
(incoming / "EGP/100/note2/IMG_9999.HEIC").write_bytes(b"not really heic")
shutil.copy(synth / "AAA/10/note5_shot0.jpg", incoming / "EGP/5/loose.jpg")
print("fake incoming ready")
