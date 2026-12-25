"""Desktop app: recognize a banknote's currency and denomination from a photo.

Run:  python -m banknote_recognition.app  [optional photo to open]

Open a photo (button, Ctrl+O, or drag and drop), or press "Random test photo"
(Ctrl+R) to classify a held-out photo the model never trained on. The bottom
row shows the image-processing steps behind the answer; click a step to
enlarge it. The side panel lists the top candidates and the two "unknown" checks.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QAction, QColor, QFont, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QMainWindow,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from banknote_recognition.predict import load_bundle, predict_image
from banknote_recognition.preprocess import read_image
from banknote_recognition.validate_dataset import SUPPORTED_SUFFIXES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "banknote_model.joblib"
IMAGE_FILTER = "Images (" + " ".join(f"*{s}" for s in sorted(SUPPORTED_SUFFIXES)) + ")"

# code: (symbol, singular name, plural name)
CURRENCIES = {
    "USD": ("$", "US Dollar", "US Dollars"),
    "EGP": ("E£", "Egyptian Pound", "Egyptian Pounds"),
}
STAGES = [
    ("detected", "Note outline", "Where the note was found, drawn in green. Keypoints are only taken inside it."),
    ("edges", "Canny edges", "Gaussian blur, Canny edge detection, then dilation. A clean 4-corner outline "
                             "here locates the note directly."),
    ("background", "Background mask", "Colour back-projection: colours more common at the photo's border than "
                                      "overall are background (black); the note is what's left (white). Used when "
                                      "the edges are too busy, e.g. on grass."),
    ("sift", "SIFT keypoints", "Local features inside the note (circle size = scale, line = orientation), "
                               "summarized as a VLAD vector for the classifier."),
    ("matches", "Matched training photo", "Keypoint matches with the most similar training photo that agree with "
                                          "one geometric transformation (RANSAC inliers)."),
]
METHODS = {
    "already cropped": "Photo is already cropped to the note",
    "edge outline": "Note found by its edge outline",
    "background removal": "Note found by background removal",
    "edge box": "Note found by its edge contour",
    "not found": "Note not found, whole photo used",
}
COLORS = {
    "text": "#111827", "muted": "#6b7280", "accent": "#2563eb",
    "good": ("#dcfce7", "#166534"), "warn": ("#ffedd5", "#9a3412"), "bad": ("#fee2e2", "#991b1b"),
}
EMPTY_STATE = (
    "<div style='font-size:42px; color:#cbd5e1;'>⬇</div>"
    "<div style='font-size:16px; color:#4b5563; font-weight:600;'>Drop a banknote photo here</div>"
    "<div style='font-size:13px; color:#9ca3af;'>or use <b>Open photo…</b> or <b>Random test photo</b></div>"
)
STYLE = """
QWidget#root { background: #f3f4f6; }
QLabel { color: #111827; }
QLabel#appTitle { font-size: 22px; font-weight: 700; }
QLabel#subtitle, QLabel#muted { color: #6b7280; font-size: 12px; }
QLabel#overline { color: #6b7280; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
QLabel#cardTitle { color: #374151; font-size: 13px; font-weight: 700; }
QLabel#chip { background: #e0e7ff; color: #3730a3; border-radius: 10px; padding: 2px 10px;
              font-size: 11px; font-weight: 600; }
QPushButton { border-radius: 8px; padding: 9px 18px; font-size: 13px; font-weight: 600; }
QPushButton#primary { background: #2563eb; color: white; border: none; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:pressed { background: #1e40af; }
QPushButton#secondary { background: white; color: #1f2937; border: 1px solid #d1d5db; }
QPushButton#secondary:hover { background: #f9fafb; border-color: #9ca3af; }
QPushButton:disabled { background: #e5e7eb; color: #9ca3af; border: none; }
QFrame#card { background: white; border: 1px solid #e5e7eb; border-radius: 12px; }
QFrame#divider { background: #e5e7eb; border: none; min-height: 1px; max-height: 1px; }
QLabel#imageView { background: #f9fafb; border-radius: 8px; color: #9ca3af; }
QLabel#imageView[dropzone="true"] { border: 2px dashed #d1d5db; }
QLabel#imageView[dragging="true"] { border: 2px dashed #2563eb; background: #eff6ff; }
QFrame#stageTile { background: transparent; border: 2px solid transparent; border-radius: 10px; }
QFrame#stageTile:hover { background: #f9fafb; }
QFrame#stageTile[selected="true"] { border: 2px solid #2563eb; background: #eff6ff; }
QLabel#stageCaption { color: #374151; font-size: 12px; font-weight: 600; }
QLabel#answer { font-size: 46px; font-weight: 800; }
QLabel#answerName { color: #374151; font-size: 16px; font-weight: 600; }
QLabel#badge { border-radius: 11px; padding: 3px 12px; font-size: 12px; font-weight: 700; }
QLabel#verdict { border-radius: 8px; padding: 9px 12px; font-size: 12px; font-weight: 600; }
QLabel#rank { background: #eef2ff; color: #4338ca; border-radius: 11px; font-size: 11px; font-weight: 700;
              min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px; }
QLabel#candidateName { font-size: 13px; }
QLabel#candidatePct { font-size: 13px; font-weight: 700; color: #374151; }
QProgressBar { background: #eef0f3; border: none; border-radius: 3px; min-height: 6px; max-height: 6px; }
QProgressBar::chunk { background: #94a3b8; border-radius: 3px; }
QProgressBar#topBar::chunk { background: #2563eb; }
QProgressBar#busy { min-height: 4px; max-height: 4px; }
QProgressBar#busy::chunk { background: #2563eb; }
QScrollArea#resultScroll, QWidget#resultContent { background: white; border: none; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #d1d5db; border-radius: 3px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QStatusBar { background: white; border-top: 1px solid #e5e7eb; color: #6b7280; }
QToolTip { background: #111827; color: white; border: none; padding: 6px 8px; border-radius: 6px; }
"""


def describe(label: str) -> tuple[str, str]:
    """'USD_1' -> ('$1', '1 US Dollar'); 'USD_100_old' -> ('$100', '100 US Dollars (old series)')."""
    currency, _, rest = label.partition("_")
    value, _, series = rest.partition("_")
    symbol, singular, plural = CURRENCIES.get(currency, ("", currency, currency))
    name = f"{value} {singular if value == '1' else plural}"
    return f"{symbol}{value}", name + (f" ({series} series)" if series else "")


def known_notes(classes) -> str:
    """'US Dollars: $1, $2, $5, $10, $50 and $100' for the classes a model was trained on."""
    by_currency: dict[str, list[str]] = {}
    for label in classes:
        by_currency.setdefault(label.split("_")[0], []).append(label)
    def value(label: str) -> int:
        digits = label.split("_")[1]
        return int(digits) if digits.isdigit() else 0

    parts = []
    for currency, labels in sorted(by_currency.items()):
        labels.sort(key=lambda label: (value(label), label))
        shorts = list(dict.fromkeys(describe(l)[0] for l in labels))
        values = shorts[0] if len(shorts) == 1 else ", ".join(shorts[:-1]) + " and " + shorts[-1]
        parts.append(f"{CURRENCIES.get(currency, ('', currency, currency))[2]}: {values}")
    return "; ".join(parts)


def to_pixmap(image: np.ndarray) -> QPixmap:
    if image.ndim == 2:
        data, fmt = np.ascontiguousarray(image), QImage.Format.Format_Grayscale8
    else:
        data, fmt = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), QImage.Format.Format_RGB888
    return QPixmap.fromImage(QImage(data.data, data.shape[1], data.shape[0], data.strides[0], fmt).copy())


def repolish(widget: QWidget) -> None:
    """Re-apply the style sheet after a dynamic property changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def make_card() -> QFrame:
    frame = QFrame()
    frame.setObjectName("card")
    shadow = QGraphicsDropShadowEffect(frame)
    shadow.setBlurRadius(18)
    shadow.setOffset(0, 2)
    shadow.setColor(QColor(15, 23, 42, 22))
    frame.setGraphicsEffect(shadow)
    return frame


def make_divider() -> QFrame:
    line = QFrame()
    line.setObjectName("divider")
    return line


def styled_label(text: str, name: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    return label


class ImageView(QLabel):
    """A label that shows an image scaled to fit, keeping its aspect ratio."""

    def __init__(self, placeholder: str = "", min_height: int = 100, min_width: int = 120):
        super().__init__(placeholder)
        self._pixmap: QPixmap | None = None
        self.setObjectName("imageView")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(min_width, min_height)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def set_image(self, image: np.ndarray) -> None:
        self._pixmap = to_pixmap(image)
        self._rescale()

    def clear_image(self, text: str = "") -> None:
        self._pixmap = None
        self.clear()
        self.setText(text)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is not None:
            area = self.contentsRect().size()
            self.setPixmap(self._pixmap.scaled(area, Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation))


class StageTile(QFrame):
    """One processing step: thumbnail + numbered caption. Click to show it large."""

    clicked = Signal(str)

    def __init__(self, key: str, number: int, title: str, tooltip: str):
        super().__init__()
        self.key, self.title = key, title
        self.setObjectName("stageTile")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tooltip)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.view = ImageView(min_height=80, min_width=70)
        caption = styled_label(f"<span style='color:#2563eb; font-weight:800;'>{number}</span>"
                               f"&nbsp;&nbsp;{title}", "stageCaption")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)  # one line; its width sets the tile's minimum
        layout.addWidget(self.view, stretch=1)
        layout.addWidget(caption)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", selected)
        repolish(self)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.clicked.emit(self.key)
        super().mousePressEvent(event)


class _Signals(QObject):
    finished = Signal(int, object)  # request id, result dict or Exception


class ClassifyTask(QRunnable):
    """Runs the model off the GUI thread so the window stays responsive."""

    def __init__(self, request_id: int, bundle: dict, image: np.ndarray, signals: _Signals):
        super().__init__()
        self.request_id, self.bundle, self.image, self.signals = request_id, bundle, image, signals

    def run(self) -> None:
        try:
            start = time.perf_counter()
            result = predict_image(self.bundle, self.image, details=True)
            result["seconds"] = time.perf_counter() - start
            self.signals.finished.emit(self.request_id, result)
        except Exception as error:  # shown in the window instead of crashing the worker
            self.signals.finished.emit(self.request_id, error)


class MainWindow(QMainWindow):
    def __init__(self, model_path: Path):
        super().__init__()
        self.setWindowTitle("Banknote Recognition")
        width, height = 1300, 880
        screen = QApplication.primaryScreen()
        if screen is not None:  # fit smaller (or highly scaled) laptop screens
            available = screen.availableGeometry()
            width, height = min(width, int(available.width() * 0.92)), min(height, int(available.height() * 0.92))
        self.resize(width, height)  # the layouts set the minimum size, so nothing gets squashed
        self.setAcceptDrops(True)
        self.bundle: dict | None = None
        self.request_id = 0
        self.expected_label: str | None = None
        self.last_result: dict | Exception | None = None
        self.stages: dict = {}
        self.selected_stage = "detected"
        self.last_dir = PROJECT_ROOT / "data" / "raw"
        self.signals = _Signals()
        self.signals.finished.connect(self.show_result)
        self._build_ui()
        self._load_model(model_path)

    # ----- layout -----------------------------------------------------------
    def _build_ui(self) -> None:
        root_widget = QWidget()
        root_widget.setObjectName("root")
        root = QVBoxLayout(root_widget)
        root.setContentsMargins(22, 16, 22, 14)
        root.setSpacing(14)
        root.addLayout(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(14)
        left.addWidget(self._build_photo_card(), stretch=3)
        left.addWidget(self._build_steps_card(), stretch=1)
        body.addLayout(left, stretch=1)
        body.addWidget(self._build_result_card())
        root.addLayout(body, stretch=1)
        self.setCentralWidget(root_widget)

        for text, shortcut, slot in (("Open photo", QKeySequence.StandardKey.Open, self.open_file),
                                     ("Random test photo", QKeySequence("Ctrl+R"), self.random_sample)):
            action = QAction(text, self)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
            self.addAction(action)

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(3)
        titles.addWidget(styled_label("Banknote Recognition", "appTitle"))
        titles.addWidget(styled_label(
            "Classical image processing: note detection, SIFT + VLAD, linear SVM, RANSAC verification", "subtitle"))
        self.chip_row = QHBoxLayout()
        self.chip_row.setSpacing(6)
        self.chip_row.addStretch()
        titles.addSpacing(4)
        titles.addLayout(self.chip_row)
        header.addLayout(titles)
        header.addStretch()

        self.sample_button = QPushButton("Random test photo")
        self.sample_button.setObjectName("secondary")
        self.sample_button.setToolTip("Classify a held-out photo the model never trained on (Ctrl+R)")
        self.sample_button.clicked.connect(self.random_sample)
        self.open_button = QPushButton("Open photo…")
        self.open_button.setObjectName("primary")
        self.open_button.setToolTip("Open a banknote photo (Ctrl+O), or drag one onto the window")
        self.open_button.clicked.connect(self.open_file)
        for button in (self.sample_button, self.open_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            header.addWidget(button, alignment=Qt.AlignmentFlag.AlignTop)
        return header

    def _build_photo_card(self) -> QFrame:
        card = make_card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(styled_label("Photo", "cardTitle"))
        top.addStretch()
        self.view_label = styled_label("", "muted")
        top.addWidget(self.view_label)
        layout.addLayout(top)
        self.photo = ImageView(EMPTY_STATE, min_height=240)
        self.photo.setTextFormat(Qt.TextFormat.RichText)
        self.photo.setProperty("dropzone", True)
        layout.addWidget(self.photo, stretch=1)
        return card

    def _build_result_card(self) -> QFrame:
        card = make_card()
        card.setFixedWidth(370)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(0, 4, 0, 4)
        # Scrolls instead of clipping when the window is short (small laptop screens).
        scroll = QScrollArea()
        scroll.setObjectName("resultScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("resultContent")
        scroll.setWidget(content)
        card_layout.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(22, 14, 22, 14)
        layout.setSpacing(6)

        layout.addWidget(styled_label("RESULT", "overline"))
        self.answer = styled_label("—", "answer")
        self.answer_name = styled_label("Open a photo to start", "answerName")
        self.answer_name.setWordWrap(True)
        layout.addWidget(self.answer)
        layout.addWidget(self.answer_name)
        badge_row = QHBoxLayout()
        self.badge = styled_label("", "badge")
        self.badge.hide()
        badge_row.addWidget(self.badge)
        badge_row.addStretch()
        layout.addSpacing(4)
        layout.addLayout(badge_row)
        self.busy = QProgressBar()
        self.busy.setObjectName("busy")
        self.busy.setRange(0, 0)
        self.busy.setTextVisible(False)
        self.busy.hide()
        layout.addWidget(self.busy)
        self.verdict = styled_label("", "verdict")
        self.verdict.setWordWrap(True)
        self.verdict.hide()
        layout.addSpacing(4)
        layout.addWidget(self.verdict)

        # Candidates and checks are hidden until there is a result.
        self.details = QWidget()
        outer = layout
        layout = QVBoxLayout(self.details)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addSpacing(10)
        layout.addWidget(make_divider())
        layout.addSpacing(8)
        self.candidates_title = styled_label("Top candidates", "cardTitle")
        layout.addWidget(self.candidates_title)
        self.candidates_note = styled_label("", "muted")
        layout.addWidget(self.candidates_note)
        layout.addSpacing(2)
        self.candidate_rows: list[tuple[QLabel, QLabel, QProgressBar]] = []
        for rank in range(1, 4):
            row = QHBoxLayout()
            row.setSpacing(10)
            rank_label = styled_label(str(rank), "rank")
            rank_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name = styled_label("", "candidateName")
            percent = styled_label("", "candidatePct")
            row.addWidget(rank_label)
            row.addWidget(name, stretch=1)
            row.addWidget(percent)
            bar = QProgressBar()
            bar.setObjectName("topBar" if rank == 1 else "otherBar")
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            layout.addLayout(row)
            layout.addWidget(bar)
            layout.addSpacing(6)
            self.candidate_rows.append((name, percent, bar))

        layout.addSpacing(4)
        layout.addWidget(make_divider())
        layout.addSpacing(8)
        layout.addWidget(styled_label("Checks", "cardTitle"))
        self.checks = styled_label("", "muted")
        self.checks.setTextFormat(Qt.TextFormat.RichText)
        self.checks.setWordWrap(True)
        layout.addWidget(self.checks)
        self.details.hide()
        outer.addWidget(self.details)
        outer.addStretch()
        return card

    def _build_steps_card(self) -> QFrame:
        card = make_card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(styled_label("How the answer was found", "cardTitle"))
        top.addStretch()
        top.addWidget(styled_label("Click a step to enlarge it · hover for details", "muted"))
        layout.addLayout(top)
        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.tiles: dict[str, StageTile] = {}
        for number, (key, title, tooltip) in enumerate(STAGES, start=1):
            tile = StageTile(key, number, title, tooltip)
            tile.clicked.connect(self.select_stage)
            tiles.addWidget(tile)
            self.tiles[key] = tile
        layout.addLayout(tiles, stretch=1)
        self.tiles[self.selected_stage].set_selected(True)
        return card

    # ----- model ------------------------------------------------------------
    def _add_chip(self, text: str) -> None:
        self.chip_row.insertWidget(self.chip_row.count() - 1, styled_label(text, "chip"))

    def _load_model(self, model_path: Path) -> None:
        try:
            self.bundle = load_bundle(model_path)
        except FileNotFoundError:
            self.open_button.setEnabled(False)
            self.sample_button.setEnabled(False)
            self.answer_name.setText("No trained model found")
            self.checks.setText(f"Expected {model_path}.<br>Train one first:<br>"
                                "<code>python -m banknote_recognition.train</code>")
            self.statusBar().showMessage("No model loaded")
            return
        classes = self.bundle["classes"]
        currencies = sorted({label.split("_")[0] for label in classes})
        accuracy = self.bundle.get("metrics", {}).get("test_accuracy")
        features = " + ".join(f.upper() for f in self.bundle["features"])
        model_names = {"linsvm": "linear SVM", "svm": "RBF SVM", "rf": "Random Forest"}
        model = model_names.get(self.bundle.get("model_name", ""), self.bundle.get("model_name", ""))
        self._add_chip(f"SIFT {features} + {model}" if "VLAD" in features else f"{features} + {model}")
        if self.bundle.get("verifier") is not None:
            self._add_chip("RANSAC geometric check")
        self._add_chip(f"{len(classes)} classes · {' / '.join(currencies)}")
        if accuracy is not None:
            self._add_chip(f"{accuracy:.1%} test accuracy")
        has_samples = bool(self.bundle.get("test_samples"))
        self.sample_button.setEnabled(has_samples)
        if not has_samples:
            self.sample_button.setToolTip("Retrain the model to enable held-out test photos")
        self.statusBar().showMessage(f"Model loaded from {model_path}")

    # ----- input ------------------------------------------------------------
    def open_file(self) -> None:
        start = self.last_dir if self.last_dir.exists() else Path.home()
        name, _ = QFileDialog.getOpenFileName(self, "Open banknote photo", str(start), IMAGE_FILTER)
        if name:
            self.last_dir = Path(name).parent
            self.classify(Path(name))

    def random_sample(self) -> None:
        if not self.bundle or not self.bundle.get("test_samples"):
            return
        path, label = random.choice(self.bundle["test_samples"])
        path = Path(path)
        self.classify(path if path.is_absolute() else PROJECT_ROOT / path, expected=label)

    def _set_dragging(self, dragging: bool) -> None:
        self.photo.setProperty("dragging", dragging)
        repolish(self.photo)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if any(Path(url.toLocalFile()).suffix.lower() in SUPPORTED_SUFFIXES for url in event.mimeData().urls()):
            event.acceptProposedAction()
            self._set_dragging(True)

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._set_dragging(False)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._set_dragging(False)
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in SUPPORTED_SUFFIXES:
                self.classify(path)
                break

    def classify(self, path: Path, expected: str | None = None) -> None:
        if self.bundle is None:
            return
        self.request_id += 1
        self.expected_label = expected
        try:
            image = read_image(path)
        except (OSError, ValueError) as error:
            self.show_result(self.request_id, error)
            return
        self.stages = {}
        self.photo.setProperty("dropzone", False)
        repolish(self.photo)
        self.photo.set_image(image)
        self.view_label.setText(path.name)
        for tile in self.tiles.values():
            tile.view.clear_image("")
        self.answer.setText("…")
        self.answer.setStyleSheet("color: #9ca3af;")
        self.answer_name.setText("Analysing…")
        self.badge.hide()
        self._hide_verdict()
        self.details.hide()
        self.busy.show()
        self.statusBar().showMessage(str(path))
        QThreadPool.globalInstance().start(ClassifyTask(self.request_id, self.bundle, image, self.signals))

    # ----- output -----------------------------------------------------------
    def select_stage(self, key: str) -> None:
        self.selected_stage = key
        for tile_key, tile in self.tiles.items():
            tile.set_selected(tile_key == key)
        self._show_selected_stage()

    def _show_selected_stage(self) -> None:
        image = self.stages.get(self.selected_stage)
        if image is None:
            return
        self.photo.set_image(image)
        number = [k for k, _, _ in STAGES].index(self.selected_stage) + 1
        self.view_label.setText(f"Showing step {number}: {self.tiles[self.selected_stage].title}")

    def _set_badge(self, text: str, tone: str) -> None:
        background, foreground = COLORS[tone]
        self.badge.setText(text)
        self.badge.setStyleSheet(f"background: {background}; color: {foreground};")
        self.badge.show()

    def _set_verdict(self, text: str, tone: str) -> None:
        background, foreground = COLORS[tone]
        self.verdict.setText(text)
        self.verdict.setStyleSheet(f"background: {background}; color: {foreground};")
        self.verdict.show()

    def _hide_verdict(self) -> None:
        self.verdict.setText("")
        self.verdict.hide()

    def show_result(self, request_id: int, result) -> None:
        if request_id != self.request_id:
            return  # a newer photo was opened meanwhile
        self.last_result = result
        self.busy.hide()
        if isinstance(result, Exception):
            self.answer.setText("Error")
            self.answer.setStyleSheet(f"color: {COLORS['bad'][1]};")
            self.answer_name.setText(f"Could not analyse this file. {result}")
            self.badge.hide()
            self._hide_verdict()
            self.details.hide()
            return
        self.details.show()

        confidence = result["confidence"]
        best_short, best_name = describe(result["best_guess"])
        verified = result.get("inliers") is not None

        self.stages = result["stages"]
        for key, tile in self.tiles.items():
            if self.stages.get(key) is not None:
                tile.view.set_image(self.stages[key])
            elif key == "matches" and verified:
                tile.view.clear_image("no training photo matched")
            else:
                tile.view.clear_image("not used by this model")
        self._show_selected_stage()
        if result["label"] == "unknown":
            self.answer.setText("Unknown")
            self.answer.setStyleSheet(f"color: {COLORS['warn'][1]};")
            if result["too_far"]:
                reason = f"Doesn't look like any banknote the model knows ({known_notes(self.bundle['classes'])})."
            elif verified:
                reason = f"Too few keypoints match a known note. Best guess: {best_name}."
            else:
                reason = f"Not confident enough. Best guess: {best_name}."
            # The training pictures show the front of each note, so a back side is the most common miss.
            self.answer_name.setText(f"{reason}\nTip: photograph the front of the note, flat and well lit.")
            self._set_badge(f"Only {result['inliers']} matching keypoints" if verified
                            else f"Best guess {confidence:.0%}", "warn")
            self.candidates_title.setText("Closest matches")
        else:
            self.answer.setText(best_short)
            self.answer.setStyleSheet(f"color: {COLORS['text']};")
            self.answer_name.setText(best_name)
            self._set_badge(f"✓ {result['inliers']} matching keypoints" if verified
                            else f"{confidence:.0%} confident", "good")
            self.candidates_title.setText("Top candidates")
        if result.get("top_from_matches"):
            self.candidates_note.setText("share of geometrically verified keypoint matches")
        elif verified:
            self.candidates_note.setText("classifier probability (no keypoints matched a training photo)")
        else:
            self.candidates_note.setText("classifier probability")

        if self.expected_label:
            _, expected_name = describe(self.expected_label)
            if result["label"] == self.expected_label:
                self._set_verdict(f"✓  Correct. This held-out test photo is {expected_name}.", "good")
            elif result["label"] == "unknown":
                self._set_verdict(f"Held-out test photo of {expected_name}; the model said unknown.", "warn")
            else:
                self._set_verdict(f"✗  Wrong. This held-out test photo is {expected_name}.", "bad")
        else:
            self._hide_verdict()

        for (name, percent, bar), (label, probability) in zip(self.candidate_rows, result["top"]):
            short, full = describe(label)
            name.setText(f"<b>{full}</b>")
            percent.setText(f"{probability:.0%}")
            bar.setValue(round(probability * 100))

        b = self.bundle
        good, bad, info = (f"<span style='color:{c}; font-weight:700;'>{s}</span>"
                           for c, s in (("#16a34a", "✓"), ("#dc2626", "✗"), ("#9ca3af", "•")))
        method = self.stages.get("method", "edge outline" if self.stages.get("corners") is not None else "not found")
        rows = [(info, METHODS.get(method, method))]
        if result["keypoints"] is not None:
            rows.append((info, f"{result['keypoints']} SIFT keypoints inside the note"))
        if verified:
            rows.append((bad if result["low_confidence"] else good,
                         f"{result['inliers']} keypoints match a training photo geometrically "
                         f"<span style='color:#9ca3af'>(needs ≥ {b['inlier_threshold']:.0f})</span>"))
        else:
            rows.append((bad if result["low_confidence"] else good,
                         f"Confidence {confidence:.0%} <span style='color:#9ca3af'>(needs ≥ {b['threshold']:.0%})"
                         f"</span>"))
        rows.append((bad if result["too_far"] else good,
                     f"Similar to training photos <span style='color:#9ca3af'>(distance {result['distance']:.2f}, "
                     f"limit {b['distance_threshold']:.2f})</span>"))
        self.checks.setText("<table cellspacing='0' cellpadding='2'>" + "".join(
            f"<tr><td width='18'>{icon}</td><td style='color:#374151'>{text}</td></tr>" for icon, text in rows
        ) + "</table>")
        match = f"  ·  best match: {Path(result['reference']).name}" if result.get("reference") else ""
        self.statusBar().showMessage(f"{self.statusBar().currentMessage().split('  ·  ')[0]}  ·  "
                                     f"analysed in {result['seconds']:.2f} s{match}")


def configure(app: QApplication) -> None:
    """Light Fusion theme + style sheet, shared by main() and tests."""
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())  # light theme even when Windows is in dark mode
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(STYLE)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?", type=Path, help="photo to open at start")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    app = QApplication(sys.argv[:1])
    configure(app)
    window = MainWindow(args.model)
    window.show()
    if args.image:
        window.classify(args.image)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
