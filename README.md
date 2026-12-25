# Banknote Recognition System: US dollars

Recognizes US dollar bills ($1, $2, $5, $10, $50 and $100) from a photo, using classical image processing and machine learning (no deep learning). The pipeline has four steps:

1. Find the note in the photo (Canny edges, or colour back-projection on busy backgrounds). A picture that is already cropped to the note is used whole.
2. Cut the note out at full resolution and describe it with SIFT keypoints, summarized as a VLAD vector.
3. Classify it with a linear SVM.
4. Confirm the answer by geometrically matching keypoints against training pictures (RANSAC).

A PySide6 desktop app shows the answer and the processing steps behind it. It says "unknown" for notes it was not trained on, including the $20, which the dataset lacks.

![Banknote Recognition Desktop App](assets/app_demo.png)

**Results** (details under "Results"):
- **Accuracy:** 99.2% on 605 held-out test pictures (600 right), and 98.8% for the classifier alone, before the RANSAC check. Each test picture is a distinct picture: no copy of it was used for training.
- **Phone-style photos:** 99.6% on 525 simulated phone photos of the test notes (523 right). These are photos of the note on a table, cloth or grass, turned, tilted, shadowed and blurred. The note's outline is found in 495 of them, overlapping the true outline by 0.92 on average (intersection over union).
- **No wrong answers:** each of the 5 wrong guesses on test pictures and the 2 on simulated photos fails a check, so the app answers "unknown" for them. Every answer the app gives on the test set is right.
- **Unknown notes:** all 160 synthetic fake notes and all 3,000 real photos of Indian and Thai notes are answered "unknown".
- **Cost of the unknown checks:** the app answers 94.4% of genuine test pictures and 96.6% of the simulated photos; the rest get "unknown".

## Classical image processing, no deep learning

Every stage is a hand-designed image-processing algorithm or a classical (pre-deep-learning) machine-learning method. There is no neural network anywhere: none is defined, trained, downloaded or installed. The environment has no PyTorch, TensorFlow, Keras or ONNX, and OpenCV's `dnn` module is not used. The dependencies are OpenCV, scikit-image, scikit-learn, NumPy, joblib, matplotlib, Pillow and PySide6 (`pyproject.toml`).

| Stage | Technique | Kind | Origin |
|---|---|---|---|
| Find the note | Canny edges, dilation, contours, polygon approximation | image processing | Canny 1986 |
| | LAB colour-histogram back-projection, morphology | image processing | Swain & Ballard 1991 |
| Normalize | perspective warp, Gaussian smoothing, CLAHE contrast equalization | image processing | Zuiderveld 1994 (CLAHE) |
| Describe | SIFT keypoints, as RootSIFT | hand-crafted local features | Lowe 2004; Arandjelović & Zisserman 2012 |
| | VLAD encoding over 128 k-means visual words | classical feature encoding | Jégou et al. 2010 |
| Classify | linear SVM, with sigmoid (Platt) calibration | classical machine learning | Cortes & Vapnik 1995; Platt 1999 |
| Verify | ratio-test keypoint matching + RANSAC homography | geometric image matching | Lowe 2004; Fischler & Bolles 1981 |
| Reject unknowns | thresholds on RANSAC inliers and nearest-neighbour VLAD distance | rule | |
| Compared, not used | HSV histogram, HOG, LBP; RBF SVM, random forest, bag of visual words | hand-crafted features, classical ML | Dalal & Triggs 2005; Ojala et al. 2002; Breiman 2001; Csurka et al. 2004 |

**What is learned from the training pictures,** all on the CPU:
- the 128 k-means centres of the SIFT descriptors;
- the linear SVM's weights, one per class over the 16,384 VLAD dimensions, and their calibration;
- the training pictures' SIFT keypoints, kept as references for RANSAC matching;
- the two "unknown" thresholds.

The model file `models/banknote_model.joblib` holds exactly these, plus the test results. The features themselves (edges, SIFT, VLAD) are fixed formulas, not learned filters.

## Dataset

**USD Bill Classification Dataset.** Aishwarya Hiremath, Kaggle: [kaggle.com/datasets/aishwaryatechie/usd-bill-classification-dataset](https://www.kaggle.com/datasets/aishwaryatechie/usd-bill-classification-dataset). The uploader states an MIT license.

- **Provenance:** the uploader collected the images from Google Images and cropped them to the note, without listing the original sources. Because the original photo copyrights are unclear, this repository does not redistribute the dataset images; download them directly from Kaggle using the command in [Workflow](#workflow).
- **Download:** `usd-bill-classification-dataset.zip`, downloaded to `data/external/usd/` through Kaggle's public download link. It is 690,482,407 bytes, with SHA-256 `24C512B8...8550AB` (full value in [Workflow](#workflow)).
- **Contents:** 3,912 image files (3,666 JPG, 189 PNG, 57 JPEG):

  | Folder | Files |
  |---|---|
  | 1 Dollar | 605 |
  | 2 Doolar (misspelt in the dataset) | 617 |
  | 5 Dollar | 617 |
  | 10 Dollar | 764 |
  | 50 Dollar | 685 |
  | 100 Dollar | 618 |
  | Test Set (one `<N>_Dollar_Bill.jpg` per value) | 6 |

- **What the pictures look like:**
  - Flat, tightly cropped web pictures, almost all of the **front** side. A few backs exist (test picture `usd5_0103.jpg` is the back of a $5), too few to learn backs from.
  - Several design series per note, from small-portrait older notes to the colourised modern designs.
  - Strong colour casts, and the occasional stock-photo watermark.
  - There is **no $20** folder. The app answers "unknown" for a $20 unless you add your own $20 photos.
- **Duplicates (important for evaluation):** the same picture often appears many times, as re-uploads or colour-tinted copies. One picture appears 138 times. `import_usd.py` finds these copies and keeps one of each (see Method, step 0):

  | | Count |
  |---|---|
  | Files read | 3,912 |
  | Too small (shorter side under 100 px) | −18 |
  | Extra copies of a picture (217 pictures had 2+ copies) | −867 |
  | Same picture under two denominations | 0 |
  | Not a real note (label fix) | −1 |
  | **Distinct pictures kept** | **3,026** |

  Per note: $1 523 · $2 456 · $5 480 · $10 507 · $50 577 · $100 483. One $1 bill filed under $2 is counted as a $1 (label fix).
- **Split:** per note, 60% of pictures for training, 20% for validation and 20% for test. That gives 1,816 / 605 / 605 pictures; each note has 91–115 test pictures. Split seed is 42.

### Label check

Web pictures sorted into folders can be mislabelled, so every picture's label was checked out of fold (`experiments/label_scan.py`):
- the pictures were split into 5 folds, with every copy group kept in one fold;
- each fold was classified by VLAD + linear SVM + RANSAC trained on the other four;
- the 10 pictures whose answer differed from their folder were looked at by eye.

Two were real label errors. They are listed in `data/usd_label_fixes.csv`, which `import_usd.py` applies to every copy of the picture, and noted in `data/raw/import_log.csv`:

| Picture (in the zip) | Folder | Fix |
|---|---|---|
| `2 Doolar/s-l120019_12.jpg` | $2 | it is a $1 bill: moved to $1 |
| `1 Dollar/0ZWRfb25f...NC5qcGc.jpg` | $1 | not a real note (garbled lettering, "OOEDE DOLLADARS"): dropped |

The other 8 are labelled correctly and are just hard: close-ups of part of a note, a 1915 $10, a 1929 $100, 1990s close-ups and watermarked stock photos. They were left as they are.

The fixes were made before the final model was trained and before its test results were seen. They were found with the earlier model, whose test results were already known: one of its three test errors was the mislabelled $1.

## Method

0. **Import and de-duplication (`import_usd.py`).**
   - **Reading:** every image is read straight from the zip, turned upright (EXIF), and shrunk to at most 1024 px.
   - **Copy test:** two images are copies of one picture when both of these hold:
     - their 256-bit difference hashes (16×16 dHash) differ in at most 30 bits;
     - their 32×32 grayscale thumbnails correlate at 0.95 or more.
   - **Why this test:** the usual 64-bit hashes can't tell "same picture" from "same note design". Every US note has the same layout, so 512 pairs of *different* denominations were within 4 bits of each other. The rule above found 1,616 copy pairs and none across denominations.
   - **Result:** copies are chained into groups. Each group keeps its largest copy, and a log of every decision is written to `data/raw/import_log.csv`.
   - **Label fixes:** the fixes in `data/usd_label_fixes.csv` are applied to the whole copy group (see "Label check").
   - **Re-imports** rewrite only files whose bytes changed, so the feature caches stay valid.
1. **Find the note (`preprocess.locate_note`).**
   - **Already cropped:** a picture at least 1.9 times as wide as tall is already cropped to the note, so it is used whole. Banknotes are 2.0–2.6 times as wide as tall; camera photos are 1.33 (4:3) or 1.78 (16:9). This applies to 88.5% of the dataset.

     Without this rule, background removal on a tight crop treats the note's own edge colours as background and keeps only the middle. That threw away the corner numbers on 43% of the crops it handled.
   - **Otherwise**, the methods below are tried in order; the first that succeeds is used:
     1. **Edge outline.** Canny edges, then dilation, then the largest contour. It is accepted if it is a clean convex quadrilateral.
     2. **Background removal (colour back-projection).**
        - Build LAB colour histograms (8×16×16 bins) of a thin band around the image border and of the whole image.
        - For each colour, divide its share of the border by its share of the whole image. A low ratio means the colour is rare at the border, so it belongs to the note.
        - Mark pixels with a smoothed ratio below 0.6 as foreground, and clean the mask with morphology.
        - Fit a rotated rectangle to the largest region, if it covers 8–92% of the image and is at least 50% rectangular.

        This finds notes on grass, wood grain and patterned cloth, where edge detection only sees texture.
     3. **Edge box.** The rotated bounding box of the largest edge contour, if it covers at most 85% of the image.

     If none of these succeeds, the whole photo is used.
   - **Corner order:** the four corners are sorted by angle around their centre, starting from the top-left one. (Sorting by x+y and x−y, the usual shortcut, mixes up corners when a note is turned about 45°; the simulated photos exposed this.)
2. **Global features (for comparison only).**
   - The note is perspective-warped to 256×128 (landscape), smoothed with a Gaussian filter, and given CLAHE on the LAB lightness channel.
   - The features are an HSV colour histogram, HOG and LBP.
   - Training notes also get a 180°-rotated copy.
3. **SIFT keypoints (`bovw.py`).**
   - The note is found on a copy shrunk to 1024 px. Its bounding box, plus a 3% margin, is then cut from the full-resolution image and resized to at most 800 px. A note that fills only part of a phone photo therefore keeps its fine print, instead of shrinking with the whole photo.
   - Up to 1,500 SIFT keypoints are detected on the CLAHE-equalized crop, only inside the note's outline.
   - The descriptors are converted to RootSIFT.
4. **VLAD encoding.**
   - 128 k-means centres are fitted on training descriptors only.
   - For each centre, the encoding sums the residuals (descriptor − centre) of the descriptors assigned to it.
   - The result is intra-, power- and L2-normalized into a 16,384-dimensional vector.
5. **Simulated phone photos (`simulate_photos.py`).** The pictures are flat web crops, but the app is used by pointing a camera at a note. So each picture that shows a whole note becomes one simulated photo:
   - **Scene:** a 1280×960 frame with a generated background: plain table, wood grain, fabric weave, grass-like texture or cloudy marble.
   - **Note:** 40–75% of the frame width; turned near 0° or 180° (±25°), or to any angle 15% of the time; tilted in perspective; with a soft shadow.
   - **Camera:** uneven lighting, a colour cast, exposure changes, blur on half the photos, sensor noise and JPEG compression.
   - **Splits:** each split's photos are made from that split's pictures only. The 1,566 train photos are added to training; the 511 validation photos help set the "unknown" cut-offs; the 525 test photos are scored separately. The note's true corners are saved, to score the note localization.

   Close-ups of part of a note (424 pictures) get no photo.
6. **Classifier.** Linear SVM (C=1, balanced class weights), calibrated with 3-fold `CalibratedClassifierCV`, trained on the 1,816 training pictures and their 1,566 simulated photos.
7. **Geometric verification (`matching.py`).** The classifier only sees *which* local patterns occur; verification also checks *where* they are.
   - **Candidates:** for each of the classifier's top 3 classes, the 5 most VLAD-similar training pictures of that class.
   - **Matching:** each candidate is matched to the photo's 1,000 strongest keypoints with Lowe's ratio test (0.8).
   - **Inliers:** a homography is fitted with RANSAC (8 px threshold). Only matches consistent with one view of a flat note count as "inliers".
   - **Answer:** the class whose training picture shares the most inliers.
   - **Percentages:** the app's percentages are each class's share of these verified matches.
8. **Unknown rejection.** A photo is answered only if it passes two checks:
   - **Matching check:** enough RANSAC inliers.
   - **Distance check:** the VLAD vector is close enough to the nearest training picture or training photo.

   Otherwise the answer is "unknown". The two cut-offs are set together, so that they answer 95% of the validation pictures and validation photos combined. (Setting each check to keep 95% on its own answers only about 93%, because they reject partly different pictures.)

## Results

All numbers are on held-out test data: the 605 test pictures and their 525 simulated photos. The model never saw them, either in training or when its thresholds were set. The files are in `reports/`:
- `metrics.json`, `classification_report.txt`, `confusion_matrix.png` and `comparison.csv`;
- `test_predictions.csv`: every test picture and photo, with its answer, inliers and distance;
- `photo_evaluation.csv`: the simulated test photos, with the found outline and its overlap with the true one.

| Metric | Test pictures | Simulated phone photos |
|---|---|---|
| Count | 605 | 525 |
| **Accuracy** (with RANSAC verification) | **99.2%** (600) | **99.6%** (523) |
| Classifier alone (VLAD + linear SVM) | 98.8% (598) | 99.8% (524) |
| Answered (not "unknown") | 94.4% (571) | 96.6% (507) |
| Accuracy on the answered ones | 100% | 100% |
| Validation accuracy | 99.5% | 100% |

- **How accuracy is counted:** "accuracy" counts the model's best guess for every picture, including those the app answers "unknown".
- **When the app says "unknown":** if either check fails:
  - **Matching check:** at least 106 RANSAC inliers;
  - **Distance check:** a VLAD distance of at most 1.254.
- **Test macro F1:** 99.2%.
- **Per note** (right / count, and share answered):

  | Note | Test pictures | Answered | Simulated photos | Answered |
  |---|---|---|---|---|
  | $1 | 105/105 | 90.5% | 88/88 | 96.6% |
  | $2 | 90/91 | 98.9% | 84/85 | 96.5% |
  | $5 | 94/96 | 97.9% | 89/89 | 94.4% |
  | $10 | 100/101 | 91.1% | 86/87 | 97.7% |
  | $50 | 115/115 | 96.5% | 97/97 | 97.9% |
  | $100 | 96/97 | 91.8% | 79/79 | 96.2% |

![Test confusion matrix](assets/confusion_matrix.png)

- **The five wrong guesses** on test pictures all fail a check, so the app answers "unknown" for each:
  - **`usd10_0079.jpg`:** a 1915 Federal Reserve Bank Note, a series not otherwise in the data. Best guess $100, with only 9 inliers.
  - **`usd2_0050.jpg`:** a $2 of an unusual design, marked "Series 2012", which is not a real $2 series. Best guess $5; it has 142 inliers but fails the distance check (1.294).
  - **`usd5_0103.jpg`:** the back of a $5 (Lincoln Memorial). The training pictures are fronts. Best guess $50, 29 inliers.
  - **`usd5_0202.jpg`:** a creased close-up of a 1985 $5, showing about two-thirds of it. Best guess $50, 27 inliers.
  - **`usd100_0048.jpg`:** a $100 stock image, tinted blue and overlaid with binary digits. Best guess $10, 33 inliers.

  The two wrong guesses on simulated photos are photos of the first two pictures, and are also answered "unknown".

### Simulated phone photos

`evaluate_photos.py` runs the app's `predict_image()` on the 525 simulated test photos and compares the note outline it finds with the true one (overlap = intersection over union of the two outlines):

| Note found by | Photos | Best guess right | Answered | Mean overlap | Overlap ≥ 0.8 |
|---|---|---|---|---|---|
| Edge outline | 275 | 99.3% | 97.8% | 0.96 | 100% |
| Background removal | 214 | 100% | 96.7% | 0.86 | 93.0% |
| Edge box | 6 | 100% | 100% | 0.86 | 83.3% |
| Not found (whole photo used) | 30 | 100% | 83.3% | – | – |
| **All** | **525** | **99.6%** | **96.6%** | 0.92 where found | 91.2% |

| Background | Photos | Best guess right | Answered | Overlap ≥ 0.8 |
|---|---|---|---|---|
| Plain table | 116 | 99.1% | 94.8% | 93.1% |
| Wood grain | 99 | 100% | 98.0% | 99.0% |
| Fabric weave | 101 | 100% | 98.0% | 94.1% |
| Grass-like texture | 101 | 100% | 96.0% | 93.1% |
| Cloudy marble | 108 | 99.1% | 96.3% | 77.8% |

- **Localization:** the edge outline is nearly exact when it succeeds, and background removal handles most of the textured backgrounds the edges can't.
- **Marble is the hardest background:** 19 of the 30 photos where the note isn't found are on marble, probably because the pale, cloudy marble is close to the colour of the note's paper. The note is still recognized from the whole photo, but fewer of these photos pass the checks.
- **When the note isn't found,** the best guess is still right on all 30, because the note's own SIFT keypoints still match. But part of the 1,500 keypoints then land on the background, so fewer match: all 5 of these photos that get "unknown" fail the matching check.

**Effect of the changes on photos.** The two changes made for phone photos were cutting the note out at full resolution before SIFT (Method, step 3) and training on simulated photos (step 5):

| Model | Best guess right | Answered | Wrong answers given |
|---|---|---|---|
| Before both changes (SIFT on the whole photo shrunk to 800 px, web pictures only)* | 99.0% | 67.1% | 1 |
| Note cut out before SIFT, web pictures only (`reports/without_photos`) | 99.6% | 89.7% | 1 |
| Note cut out before SIFT, plus simulated training photos (final) | 99.6% | 96.6% | 0 |

\* Measured on an earlier set of 517 simulated test photos, made before the label fixes, with the model of that time.

- **Why photos were often answered "unknown":** a note that fills half a phone photo got half the SIFT resolution, and a photo scene is far, in VLAD distance, from every flat web picture. So the best guess was nearly always right, but the distance check often rejected the photo.
- **What each change did:** cutting the note out fixed the resolution. The training photos teach the classifier the photo look and give the distance check photo neighbours.
- **The cost on web pictures:** the final model answers 94.4% of the test pictures instead of 95.9%, and gets the best guess right on 99.2% instead of 99.3% (600 against 601 of 605).

**What they don't show:** the simulation pastes a flat note into a generated scene. Real photos also have folds and crumples, glare, fingers holding the note, focus blur and real camera colour. Only real photos measure that (see "Adding your own photos").

### Feature and classifier comparison

Validation accuracy on the 605 validation pictures, from `train --compare`. The best combination on validation becomes the final model.

| Features | RBF SVM | Random forest | Linear SVM |
|---|---|---|---|
| HSV colour histogram | 51.2% | 57.5% | 35.9% |
| LBP texture | 88.1% | 81.7% | 66.8% |
| HOG | 95.7% | 93.7% | 95.2% |
| HSV + HOG + LBP | 94.2% | 93.4% | 95.0% |
| SIFT, bag of visual words | 98.0% | 95.5% | 97.5% |
| **SIFT, VLAD** | 99.0% | 97.7% | **99.3%** |
| HSV + VLAD | 98.0% | 98.0% | 99.3% |

- **Colour is nearly useless for US notes.** Every denomination is green and grey, and the pictures carry strong colour casts. Colour alone is right only about half the time, against 1 in 6 by chance.
- **Local keypoints work best.** SIFT keypoints describe the printed details: portrait, numerals, seals and lettering. VLAD keeps how each descriptor differs from its visual word, which a bag of words throws away, so it beats the bag of words.
- **Adding colour doesn't help.** HSV + VLAD ties with VLAD alone, so the final model uses VLAD alone.

### Unknown rejection

`check_unknown.py` runs the trained model on pictures of notes it was never trained on:

| Pictures | Count | Answered "unknown" | Failed matching only | Failed distance only | Failed both |
|---|---|---|---|---|---|
| Synthetic fake notes (`data/synthetic_fakes`, two invented designs) | 160 | **100%** | 0 | 0 | 160 |
| Real Indian and Thai notes (phone photos) | 3,000 | **100%** | 154 | 0 | 2,846 |
| Genuine US test pictures (for comparison) | 605 | 5.6% | 4 | 15 | 15 |
| Genuine simulated test photos (for comparison) | 525 | 3.4% | 12 | 1 | 5 |

- **The matching check does most of the work.** A foreign note shares hardly any geometrically consistent keypoints with a US note: the 3,000 Indian and Thai photos had a median of 8 inliers and at most 65, and the fakes at most 23, against the 106 needed.
- **The distance check is a second line of defence.** On its own it would have caught all the fakes and 2,846 of the 3,000 foreign photos (94.9%).

Per-image results: `reports/unknown_check_synthetic.csv` and `reports/unknown_check_inr_thb.csv`. The Indian/Thai photos were deleted after this check (see "Earlier version").

### Duplicates: what a naive split would have reported

The same pipeline (without simulated photos), trained and tested on a random split that keeps every copy of every picture (`import_usd --max-copies 1000` into `data/raw_all_copies`, then `make_splits --ungrouped`):

| Split | Test pictures | Test pictures with a copy in training | Test accuracy | Classifier alone |
|---|---|---|---|---|
| **Grouped, one copy of each picture (used)** | 605 | 0 | **99.3%** | 98.7% |
| Random, all copies kept | 779 | 218 (28%) | 99.9% | 99.9% |

- **What it shows:** more than a quarter of the naive split's test pictures are copies of training pictures, often only re-tinted, so that split partly measures memory, not recognition.
- **How much it inflates the score:** 0.5 points with verification and 1.2 without. Even the clean task is easy, because the pictures are flat, frontal crops.

### Known weak spots

- **Front side only.** The training pictures are fronts, so the back of a note will most likely come back "unknown" (as the $5 back in the test set does). Fixing this needs pictures of backs.
- **Simulated, not real, camera photos.** The simulated photos test turned, tilted, shadowed and blurred notes on varied backgrounds, but not folds, glare, fingers or real lenses. Accuracy on live photos is not yet measured; your own photos measure it (see "Adding your own photos").
- **No $20.** The dataset has none, so the model answers "unknown" for a $20 until you add $20 photos.
- **Genuine notes answered "unknown":** 5.6% of test pictures and 3.4% of simulated photos.
  - **Which pictures:** mostly close-ups that show only part of the note, pictures with stock-photo watermarks, odd tints and older series.
  - **Which check failed (test pictures):** 15 failed only the distance check, 4 only the matching check, and 15 both.
  - **By note:** $1, $10 and $100 are hit hardest (90–92% answered).
  - **Trade-off:** lowering the thresholds would answer more of these, but would also let more unknown notes through.
- **Dataset quality.** Some pictures carry stock-photo watermarks, and the uploader's license claim is weak (see Dataset). The label check found two mislabelled pictures; others may remain among pictures the model gets right anyway.

## Earlier version: Indian rupees and Thai baht

The project first used 3,000 phone photos of 15 Indian and Thai notes: Meshram, V., Patil, K., Thamkrongart, P. & Chumchu, P. (2021), *Dataset of Indian (Rupees) and Thai (Baht) Banknotes with Annotations*, Mendeley Data, V1, doi:[10.17632/2kfz5yc7pt.1](https://doi.org/10.17632/2kfz5yc7pt.1), CC BY 4.0. That dataset holds the same physical notes photographed in capture sessions, so whole sessions were held out for testing. Its results:

| Metric | Value |
|---|---|
| Test accuracy | 97.8% |
| Classifier alone | 95.5% |
| Accuracy on answered photos (91% answered) | 99.6% |
| Same pipeline on a random split | 99.2% |

Note localization, VLAD and RANSAC verification were developed on it (see "Experiments"). Its photos were used one last time to test unknown rejection on the final US model (see "Unknown rejection"), after which that dataset, model, and import script were removed.

## Project layout

```text
assets/          app screenshot and confusion matrix used in this README
data/
  external/usd/  the downloaded Kaggle zip (not committed)
  usd_label_fixes.csv  label fixes applied on import
  incoming/      your own photos, one folder per physical note (not committed)
  raw/           USD/<value>/<image>, groups.csv, import_log.csv (not committed)
  raw_all_copies/  the same import with every duplicate copy kept (not committed)
  simulated_photos/  <split>/USD/<value>/*_photo.jpg and photos.csv (not committed)
  processed/     feature caches (not committed)
  splits/        split manifests (not committed)
  synthetic_fakes/  generated fake notes for the "unknown" check (not committed)
models/          trained model bundles (not committed)
reports/         metrics and figures (generated on training; not committed)
experiments/     exploratory scripts (see "Experiments")
docs/            guide for collecting your own photos
src/banknote_recognition/
  import_usd.py         read the Kaggle zip, remove duplicate copies, apply label fixes, write data/raw/USD + groups.csv
  import_photos.py      import own phone photos (EXIF rotation, resize, note folders)
  validate_dataset.py   readability, sizes, class counts, exact duplicates
  make_splits.py        grouped, stratified train/val/test manifest
  simulate_photos.py    simulated phone photos of each split's pictures
  preprocess.py         note localization (cropped check, edges, colour back-projection), warp, CLAHE
  preview.py            contact sheet of preprocessing stages
  features.py           HSV histogram, HOG, LBP
  bovw.py               SIFT/RootSIFT keypoints, bag of visual words, VLAD
  matching.py           RANSAC geometric verification against training pictures
  train.py              comparison and final model + reports
  predict.py            predict_image() and CLI
  check_unknown.py      how a trained model handles notes it never saw
  evaluate_photos.py    accuracy and note-outline overlap on a folder of labelled photos
  app.py                PySide6 desktop app
run_app.bat             Windows double-click launcher for the app (uses .venv)
tests/                  test_pipeline.py; run_tests.py runs it without pytest
```

## Setup

Requires Python 3.10+ (tested on Python 3.12). Clone the repository, create a virtual environment, and install the package:

```bash
git clone https://github.com/joesherif525/banknote-recognition.git
cd banknote-recognition
python -m venv .venv
```

Activate the environment and install dependencies:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

**macOS / Linux:**

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

> **Trained model weights:** `models/banknote_model.joblib` (~334 MB) is not committed to Git. Follow [Workflow](#workflow) below to download the dataset and train the model locally (about 25 minutes on CPU, including simulated photo generation).

## Workflow

Every step has `--help`. Download the dataset with Kaggle's public link (no account needed):

```powershell
New-Item -ItemType Directory -Force data\external\usd
```

```powershell
curl.exe -L -o data\external\usd\usd-bill-classification-dataset.zip https://www.kaggle.com/api/v1/datasets/download/aishwaryatechie/usd-bill-classification-dataset
```

The SHA-256 of the zip used here is `24C512B82539C2F9688B5BDB835CFE73D897099C24E0FC2C05E0F0835A8550AB`. Then:

```powershell
python -m banknote_recognition.import_usd
python -m banknote_recognition.validate_dataset --data-dir data/raw
python -m banknote_recognition.preview
python -m banknote_recognition.make_splits
python -m banknote_recognition.simulate_photos
python -m banknote_recognition.train --compare
python -m banknote_recognition.train
python -m banknote_recognition.evaluate_photos data/simulated_photos/test --corners data/simulated_photos/photos.csv
python -m banknote_recognition.check_unknown data/synthetic_fakes --out reports/unknown_check_synthetic.csv
python -m banknote_recognition.predict path\to\photo.jpg
```

- **Import** (`import_usd.py`): see Method, step 0. `--replace` re-imports. `--max-copies N` keeps up to N copies of each picture. `--fixes` names the label-fix file.
- **Split** (`make_splits.py`): every copy group stays in one split. Each class's groups are shuffled with a seed derived from the class name, so adding classes (say, $20) never changes the existing classes' splits. `--ungrouped` makes every image its own group (the naive split).
- **Simulated photos** (`simulate_photos.py`): run it after every `make_splits`. Training refuses photos whose split no longer matches the manifest. It takes about 15 minutes; files that come out identical are not rewritten.
- **Train** (`train.py`): defaults to `--features vlad --model linsvm` with RANSAC verification and the simulated photos. `--photos none` trains without them; `--no-verify` turns verification off. The first full run takes about 10 minutes and `--compare` about an hour; features are cached per image file in `data/processed`.
- **Predict** (`predict.py`): prints the label or `unknown`, the number of matching keypoints and the top-3 candidates. The desktop app calls the same `predict_image()`.
- **Tests:** `pytest` (or `python tests/run_tests.py` without pytest).

The naive-split comparison:

```powershell
python -m banknote_recognition.import_usd --dest data/raw_all_copies --max-copies 1000
python -m banknote_recognition.make_splits --data-dir data/raw_all_copies --ungrouped --out data/splits/manifest_random_copies.csv
python -m banknote_recognition.train --manifest data/splits/manifest_random_copies.csv --photos none --reports-dir reports/random_split_copies --model-out models/random_split_copies_model.joblib
```

## Adding your own photos

Your own photos do three things: they add the missing $20 and the back sides, and they show how the model does on real camera photos. Put them in one folder per physical note, as described in [docs/egyptian_photos.md](docs/egyptian_photos.md) (written for Egyptian notes, but the same steps apply):

```text
data/incoming/USD/20/note1/IMG_0001.jpg ...
data/incoming/USD/100/note1/...
```

**First, as a test** of the current model on real photos, before training on them:

```powershell
python -m banknote_recognition.evaluate_photos data/incoming --out reports/real_photos.csv
```

It reports accuracy and the share answered, per note, per localization method, and the wrong answers. A class the model doesn't know (like `20`) counts as right when it is answered "unknown".

**Then, to train on them:**

```powershell
python -m banknote_recognition.import_photos
python -m banknote_recognition.make_splits
python -m banknote_recognition.simulate_photos
python -m banknote_recognition.train
```

`import_photos.py` does the following:
- turns photos upright using the phone's EXIF tag;
- shrinks them to at most 1024 px;
- keeps the note folders, and uses each note folder as a split group, so photos of one physical note never land in both training and test.

For a new class, use at least 3 physical notes; a class with fewer than 3 notes is used for training only.

## Desktop app

Double-click `run_app.bat`, or run:

```powershell
python -m banknote_recognition.app
```

- **Loading a photo:**
  - **Open photo…** (Ctrl+O) or drag a photo onto the window; the drop zone highlights.
  - **Random test photo** (Ctrl+R) picks one of the held-out test pictures or simulated test photos stored with the model. A green, red or orange banner says whether the answer was right.
- **Result panel:**
  - **Answer:** shown in full, e.g. **$50**, "50 US Dollars", with a badge giving the number of matching keypoints. Or **Unknown**, with the reason and a tip for a better photo. The reason lists the notes the model knows ($1, $2, $5, $10, $50 and $100).
  - **Top-3 candidates:** each named in full, with its share of the geometrically verified keypoint matches.
  - **Checks:** how the note was found ("Photo is already cropped to the note" for cropped pictures), the number of SIFT keypoints, the matching check and the distance check.
- **"How the answer was found":** a row of step tiles.
  - The tiles are: note outline, Canny edges, background mask, SIFT keypoints, and the matched training picture with its RANSAC-inlier match lines.
  - Click a tile to enlarge it; hover for a one-line explanation.
- **For a live demo:** show the **front** of a $1, $2, $5, $10, $50 or $100 bill, flat and well lit. The training pictures are all fronts, so a back side will most likely come back "unknown", as will a $20.

## Experiments

`experiments/` holds exploratory scripts. Most were written for the Indian/Thai version, where note localization, VLAD and RANSAC verification were developed. They read `data/splits/manifest.csv`, so they now run on the US-dollar data.

- `exp_accuracy.py`: bag of words vs VLAD, vocabulary sizes, classifiers, RANSAC re-ranking.
- `exp_seg.py`, `seg_proto.py`: note localization variants. `seg_proto.py SAMPLE` draws them on 40 simulated test photos.
- `label_scan.py`: the out-of-fold label check (see "Label check").
- `error_sheet.py`, `none_sheet.py`: contact sheets of validation errors.
- `make_synthetic.py`, `make_fake_egp.py`: generate the fake notes and the test tree for `import_photos.py`.
- `app_smoke.py`: drives the desktop app off-screen and saves screenshots.

The scripts take their cache or output folder as the first argument. Run them from the project folder with the virtual environment activated, e.g. `python experiments/exp_accuracy.py experiments/cache`.

## License

Code is released under the [MIT License](LICENSE). Dataset images are not redistributed in this repository; see [Dataset](#dataset) for source details.
