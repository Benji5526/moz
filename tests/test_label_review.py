"""Checking labels by eye: what is recorded, what the dataset folder looks like afterwards, the window, and the comparison
that uses only checked images. Hand-made images - no footage, no model."""
import importlib
import os
import sys

import cv2
import numpy as np
import pytest

from src import label_review as review

TRAINING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training")
A, B = (0.1, 0.1, 0.3, 0.4), (0.5, 0.5, 0.9, 0.8)


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A dataset 'd1' with 4 validation images (the first two have box A) and 1 training image."""
    monkeypatch.setenv("MOZ_DATA_DIR", str(tmp_path / "data"))
    base = review.dataset_dir("d1")
    assert base.startswith(str(tmp_path))
    for part, n in (("val", 4), ("train", 1)):
        os.makedirs(os.path.join(base, "images", part))
        os.makedirs(os.path.join(base, "labels", part))
        for i in range(n):
            img = np.zeros((100, 200, 3), np.uint8)
            img[:16, :16] = (i + 1) * 30
            cv2.imwrite(os.path.join(base, "images", part, f"vid_{i:07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
            review.write_boxes(os.path.join(base, "labels", part, f"vid_{i:07d}.txt"), [A] if i < 2 else [])
    with open(os.path.join(base, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("names:\n  0: censor\n")
    return base


def label(base, i, part="val"):
    return os.path.join(base, "labels", part, f"vid_{i:07d}.txt")


def test_confirm_correct_exclude_and_undo(data):
    s = [f"vid_{i:07d}" for i in range(4)]
    assert review.stems(data, "val") == s and review.counts(data, "val")["left"] == 4
    assert review.confirm(data, "val", s[0], [A]) == "ok"                       # right as it was: the file is not touched
    assert not os.path.exists(os.path.join(data, "labels_auto", "val", s[0] + ".txt"))
    assert review.confirm(data, "val", s[1], [A, B, (0.5, 0.5, 0.5005, 0.9)]) == "edited"   # a box added (and a slip of the mouse)
    got = review.read_boxes(label(data, 1))
    assert len(got) == 2 and all(abs(x - y) < 1e-5 for x, y in zip(got[1], B))
    assert review.read_boxes(os.path.join(data, "labels_auto", "val", s[1] + ".txt")) == review.read_boxes(label(data, 0))
    assert review.confirm(data, "val", s[1], [B]) == "edited"                   # corrected again: the automatic file stays the first one
    assert len(review.read_boxes(os.path.join(data, "labels_auto", "val", s[1] + ".txt"))) == 1
    review.exclude(data, "val", s[2])
    assert not os.path.exists(os.path.join(data, "images", "val", s[2] + ".jpg")) and not os.path.exists(label(data, 2))
    assert os.path.isfile(review.image_path(data, "val", s[2])) and review.stems(data, "val") == s      # still listed
    c = review.counts(data, "val")
    assert (c["ok"], c["edited"], c["excluded"], c["checked"], c["left"]) == (1, 1, 1, 2, 1)
    assert review.checked_stems(data) == {s[0], s[1]} and review.counts(data, "train")["left"] == 1
    review.reset(data, "val", s[1])                                              # back to the automatic label, not checked
    review.reset(data, "val", s[2])
    assert len(review.read_boxes(label(data, 1))) == 1 and abs(review.read_boxes(label(data, 1))[0][0] - A[0]) < 1e-5
    assert os.path.isfile(os.path.join(data, "images", "val", s[2] + ".jpg")) and os.path.isfile(label(data, 2))
    assert review.counts(data, "val")["left"] == 3 and review.checked_stems(data) == {s[0]}


def test_comparison_can_use_checked_images_only(data, monkeypatch):
    monkeypatch.syspath_prepend(TRAINING)
    for name in ("common", "evaluate"):
        sys.modules.pop(name, None)
    ev = importlib.import_module("evaluate")

    class Nothing:
        def detect(self, img):
            return []
    images, labels = os.path.join(data, "images", "val"), os.path.join(data, "labels", "val")
    assert ev.evaluate(Nothing(), images, labels)["missed_regions"] == 2
    review.confirm(data, "val", "vid_0000000", [])                               # looked: nothing to cover here after all
    review.confirm(data, "val", "vid_0000002", [])
    review.exclude(data, "val", "vid_0000003")
    r = ev.evaluate(Nothing(), images, labels, only=review.checked_stems(data))
    assert (r["images"], r["regions"], r["missed_regions"]) == (2, 0, 0)
    assert ev.evaluate(Nothing(), images, labels)["images"] == 3                 # the excluded image is gone for every comparison
    for name in ("common", "evaluate"):
        sys.modules.pop(name, None)


# ---- the window
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_canvas_draws_selects_moves_resizes_and_deletes(app):
    from src.app.label_review_dialog import BoxCanvas
    c = BoxCanvas()
    c.resize(800, 400)
    seen = []
    c.changed.connect(lambda: seen.append(1))
    c.set_content(None, [A])
    c.press(0.6, 0.6); c.drag(0.8, 0.9); c.release()                             # drag on empty picture: a new box  # noqa: E702
    assert len(c.boxes) == 2 and c.boxes[1] == [0.6, 0.6, 0.8, 0.9] and c.selected == 1
    c.press(0.7, 0.7); c.drag(0.6, 0.6); c.release()                             # drag inside it: it moves  # noqa: E702
    assert all(abs(p - q) < 1e-9 for p, q in zip(c.boxes[1], [0.5, 0.5, 0.7, 0.8]))
    c.press(0.7, 0.8); c.drag(0.9, 0.95); c.release()                            # its corner: the size changes  # noqa: E702
    assert all(abs(p - q) < 1e-9 for p, q in zip(c.boxes[1], [0.5, 0.5, 0.9, 0.95]))
    c.press(0.95, 0.05); c.drag(0.951, 0.051); c.release()                       # a click that is not a drag adds nothing  # noqa: E702
    assert len(c.boxes) == 2 and c.selected == -1
    c.press(0.2, 0.2); c.release()                                               # click: select the first box  # noqa: E702
    assert c.selected == 0 and c.delete_selected() and len(c.boxes) == 1 and not c.delete_selected()
    c.clear_boxes()
    assert c.boxes == [] and len(seen) >= 6


def test_canvas_paints_the_boxes_over_the_picture(app, tmp_path):
    from src.app.label_review_dialog import BoxCanvas, load_pixmap
    path = str(tmp_path / "한글 이름.jpg")                                        # a path cv2.imread cannot open on Windows
    cv2.imencode(".jpg", np.full((100, 200, 3), 128, np.uint8))[1].tofile(path)
    pm = load_pixmap(path)
    assert pm is not None and (pm.width(), pm.height()) == (200, 100) and load_pixmap(str(tmp_path / "none.jpg")) is None
    c = BoxCanvas()
    c.resize(800, 500)                                                           # wider than the picture's shape: bars above and below
    c.set_content(pm, [(0.25, 0.25, 0.75, 0.75)])
    r = c.picture_rect()
    assert (round(r.width()), round(r.height()), round(r.y())) == (800, 400, 50)
    img = c.grab().toImage()
    edge, inside, outside = img.pixelColor(200, 150), img.pixelColor(400, 250), img.pixelColor(60, 100)
    assert edge.green() > 200 and edge.red() < 80                                # the box's green outline at its left edge
    assert abs(outside.red() - 128) < 12 and inside.green() > inside.red()       # picture untouched outside, tinted inside


def test_window_goes_through_the_images_and_saves_what_was_decided(data, app):
    from src.app.label_review_dialog import LabelReviewDialog
    d = LabelReviewDialog(None, "d1")
    try:
        assert d.ds_box.currentText() == "d1" and d.part == "val" and len(d.items) == 4          # opens on what is left to check
        assert d.canvas.pixmap is not None and len(d.canvas.boxes) == 1 and "아직 안 봄" in d.status.text()
        d.confirm()                                                              # image 0: right as shown
        assert d.index == 1 and review.checked_stems(data) == {"vid_0000000"}
        d.canvas.press(0.6, 0.6); d.canvas.drag(0.8, 0.9); d.canvas.release()    # image 1: a region was missing  # noqa: E702
        assert "고치는 중" in d.status.text()
        d.step(1)                                                                # moving on keeps the correction
        assert len(review.read_boxes(label(data, 1))) == 2 and review.state_of(review.load_review(data), "val", "vid_0000001") == "edited"
        d.exclude()                                                              # image 2: unclear, out
        assert d.index == 3 and review.counts(data, "val")["excluded"] == 1
        d.canvas.press(0.1, 0.1); d.canvas.drag(0.4, 0.4); d.canvas.release()    # noqa: E702
        d.close()                                                                # closing keeps the correction too
        assert len(review.read_boxes(label(data, 3))) == 1
        c = review.counts(data, "val")
        d._show_status()
        assert (c["ok"], c["edited"], c["excluded"], c["left"]) == (1, 2, 1, 0) and "확인 3 / 4장" in d.progress.text()
        d.filter_box.setCurrentIndex(d.filter_box.findData("excluded"))
        assert d.items == ["vid_0000002"] and d.canvas.dimmed
        d.confirm()                                                              # looked again: it is fine, back in
        assert os.path.isfile(os.path.join(data, "images", "val", "vid_0000002.jpg"))
        d.part_box.setCurrentIndex(d.part_box.findData("train"))
        d.filter_box.setCurrentIndex(d.filter_box.findData("all"))
        assert d.items == ["vid_0000000"]
        d.part_box.setCurrentIndex(d.part_box.findData("val"))
        d.stride.setValue(2)                                                     # every second image only
        d.step(1)
        assert d.index == 2 and d.pos.value() == 3
        d.confirm()
        assert d.index == 3
    finally:
        d.close()


def test_training_window_offers_the_review_and_the_checked_only_comparison(data, app, tmp_path, monkeypatch):
    from src import train_jobs
    from src.app import train_steps as steps
    monkeypatch.setenv(train_jobs.DIR_ENV, str(tmp_path / "jobs"))
    monkeypatch.setenv("MOZ_MODEL_REGISTRY", str(tmp_path / "registry"))
    env = {"home": "H", "python_app": "PY", "python_train": "PYT", "problems": []}
    assert "--reviewed" not in steps.cmd_evaluate(env, "d1", "m.onnx", "J") and steps.cmd_evaluate(env, "d1", "m.onnx", "J", True)[-1] != "J"
    assert "--reviewed" in steps.cmd_evaluate(env, "d1", "m.onnx", "J", reviewed=True)
    assert "아무도 눈으로 확인하지" in steps.review_text({"checked_by_eye": 0, "images": 4, "used": "all images"})
    assert "직접 확인한 장면 3장만" in steps.review_text({"checked_by_eye": 3, "corrected": 1, "images": 4, "used": "checked images only"})
    from src.app.train_dialog import TrainDialog
    t = TrainDialog()
    try:
        t.tr_name.clear()
        t.tr_name.addItem("d1")
        t.tabs.setCurrentIndex(3)
        t._show_review_state()
        assert "검증용 4장 중 직접 확인한 장면: 0장" in t.review_state.text()
        r = t.open_review()
        assert r.ds_box.currentText() == "d1" and len(r.items) == 4
        r.close()
    finally:
        t.close()
