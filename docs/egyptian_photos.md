# Taking the Egyptian banknote photos

The Egyptian photos answer a question the public dataset can't: **does the model recognize a note it has never seen before?** (A public dataset can't show this well: its pictures come from the web, where the same few designs and even the same pictures recur.) So what counts is the number of **different physical notes** (different serial numbers), not just the number of photos.

## How many

- **Notes:** at least **3 different notes per denomination**: one for training, one for validation, one for testing. **5 is better** (3 / 1 / 1). A denomination with fewer than 3 notes can be trained on but not tested.
- **Photos:** **20 per note** (shot list below). That takes about 3–4 minutes per note, so 6 denominations × 3 notes is about an hour.
- **Denominations:** whatever you can get, e.g. 5, 10, 20, 50, 100, 200 pounds (and 25 / 50 piastres if you have them). If a value exists as both a paper and a polymer note, they look different, so give them separate folders: `10_paper` and `10_polymer`.

## Camera settings

- Save as **JPEG**, not HEIC. On iPhone: Settings → Camera → Formats → **Most Compatible**. Android phones use JPEG by default.
- Normal 1× lens, no portrait mode, no filters. Flash only if the room is dark.

## Shot list for each note (20 photos)

Take every shot on **both sides** of the note (front and back), so 10 shots × 2 sides.

**Background A** (plain: table, floor, sheet of paper), 5 shots per side:
1. Flat and straight, whole note visible
2. Flat, rotated about 45°
3. Flat, upside down
4. Close-up of the left half
5. Close-up of the right half

**Background B** (something different: bed sheet, wooden table, patterned cloth), 5 shots per side:
6. Held in your hand, whole note visible
7. Folded in half
8. Slightly crumpled or bent
9. Partly covered by a finger
10. Phone tilted about 30–40° (note seen at an angle)

**Use the same few backgrounds for every denomination.** If all your 100s are on the bed and all your 50s on the table, the model can learn "bed = 100" instead of learning the note. Changing rooms and lighting between notes is good.

## Putting them on the computer

Copy the photos (USB cable, Google Photos download, etc.) into one folder per physical note:

```text
data/incoming/EGP/<denomination>/<note>/<photos>

data/incoming/EGP/100/note1/IMG_2045.jpg
data/incoming/EGP/100/note2/IMG_2071.jpg
data/incoming/EGP/10_polymer/note1/...
```

- Shoot **one note at a time**, so its 20 photos sit together in your gallery and are easy to move.
- Never put photos of the same physical note in two folders. That would leak it into both training and test.
- Folder names are up to you (`note1`, `serial_4821`, ...). Photos must be inside a note folder, not loose in the denomination folder.
- `data/incoming` keeps your untouched originals and isn't committed to git.

## Then run

```powershell
python -m banknote_recognition.import_photos
python -m banknote_recognition.check_unknown data/raw/EGP
```

1. `import_photos` fixes phone rotation, shrinks each photo to at most 1024 px (the size of the public dataset), copies it to `data/raw/EGP/...` and warns about denominations with too few notes or photos.
2. `check_unknown` is **test 1**. The current model has never seen Egyptian money, so ideally it answers "unknown" for every photo. It reports how many were rejected and what the rest were mistaken for.
3. Then retrain with the Egyptian classes included (see the README workflow). **Test 2** is the Egyptian rows of the test report: accuracy on notes the model never saw.
