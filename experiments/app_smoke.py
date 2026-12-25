"""Drive the app window offscreen and save screenshots.

Cases: EMPTY (no photo), SAMPLE (random held-out photo), STAGE:<key> (click a
step tile), or a path to an image file.
"""
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
from PySide6.QtWidgets import QApplication  # noqa: E402

from banknote_recognition import app as appmod  # noqa: E402

random.seed(int(os.environ.get("SAMPLE_SEED", "3")))
out = Path(sys.argv[1])
cases = sys.argv[2:]
qapp = QApplication([])
appmod.configure(qapp)
window = appmod.MainWindow(appmod.DEFAULT_MODEL)
window.resize(*map(int, os.environ.get("WINDOW_SIZE", "1300x880").split("x")))
window.show()


def settle():
    for _ in range(10):
        qapp.processEvents()
        time.sleep(0.01)


def wait_for_result():
    deadline = time.time() + 60
    while window.last_result is None and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    settle()


for i, case in enumerate(cases):
    window.last_result = None
    if case == "EMPTY":
        settle()
    elif case == "SAMPLE":
        window.random_sample()
        wait_for_result()
    elif case.startswith("STAGE:"):
        window.select_stage(case.split(":", 1)[1])
        settle()
    else:
        window.classify(Path(case))
        wait_for_result()
    name = f"ui_{i}.png"
    window.grab().save(str(out / name))
    r = window.last_result
    rows = [f"{n.text()} {p.text()}" for n, p, _ in window.candidate_rows]
    print(f"{name} [{case}]: answer={window.answer.text()!r} name={window.answer_name.text()!r} "
          f"verdict={window.verdict.text()!r} candidates={rows}")
