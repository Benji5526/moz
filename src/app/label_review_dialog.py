"""The label review window: every image of a training dataset with its boxes, to be confirmed or corrected by eye.

Unlike the training window this one shows frames of the footage - to the user, on this PC, and nothing is written anywhere but
the dataset folder (src/label_review.py). Mouse: drag on empty picture = new box, click a box = select, drag a selected box
= move, drag one of its corners = resize. Keys: Enter/Space = right as shown (go on), Delete = remove the selected box,
X = take the image out, A/Left and D/Right = previous/next."""
from __future__ import annotations

import os
from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget

from src import label_review as review

PART_TEXT = {"val": "검증용 (모델 채점에 쓰는 장면)", "train": "학습용"}
FILTER_TEXT = {"left": "아직 안 본 장면만", "all": "전체", "edited": "고친 장면만", "excluded": "뺀 장면만"}
STATE_TEXT = {None: "아직 안 봄", "ok": "확인함 (그대로 맞음)", "edited": "확인함 (고침)", "excluded": "뺌 (쓰지 않음)"}
HANDLE = 0.012          # how near a corner counts as grabbing it (share of the picture's width)


class BoxCanvas(QWidget):
    """The picture with its boxes. All box coordinates are shares of the picture (0..1)."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.pixmap: Optional[QPixmap] = None
        self.boxes: List[list] = []
        self.selected = -1
        self.dimmed = False
        self._drag = None                 # ("new", x0, y0) | ("move", dx, dy) | ("corner", fixed_x, fixed_y)

    def set_content(self, pixmap: Optional[QPixmap], boxes, dimmed: bool = False):
        self.pixmap = pixmap
        self.boxes = [list(b) for b in boxes]
        self.selected = -1
        self.dimmed = dimmed
        self._drag = None
        self.update()

    # ---- geometry
    def picture_rect(self) -> QRectF:
        if self.pixmap is None or self.pixmap.isNull():
            return QRectF(0, 0, self.width(), self.height())
        s = min(self.width() / self.pixmap.width(), self.height() / self.pixmap.height())
        w, h = self.pixmap.width() * s, self.pixmap.height() * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def to_share(self, pos) -> tuple:
        r = self.picture_rect()
        return (min(1.0, max(0.0, (pos.x() - r.x()) / max(1.0, r.width()))), min(1.0, max(0.0, (pos.y() - r.y()) / max(1.0, r.height()))))

    def box_at(self, x: float, y: float) -> int:
        """The smallest box under the point (a small box inside a big one must stay reachable)."""
        hit = [(((b[2] - b[0]) * (b[3] - b[1])), i) for i, b in enumerate(self.boxes) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(hit)[1] if hit else -1

    def _corner_at(self, x: float, y: float):
        if not 0 <= self.selected < len(self.boxes):
            return None
        b = self.boxes[self.selected]
        aspect = self.picture_rect().width() / max(1.0, self.picture_rect().height())
        for cx, fx in ((b[0], b[2]), (b[2], b[0])):
            for cy, fy in ((b[1], b[3]), (b[3], b[1])):
                if abs(x - cx) <= HANDLE and abs(y - cy) <= HANDLE * aspect:
                    return fx, fy
        return None

    # ---- the three steps of a drag, in shares of the picture (the mouse events only translate)
    def press(self, x: float, y: float):
        corner = self._corner_at(x, y)
        if corner is not None:
            self._drag = ("corner",) + corner
            return
        i = self.box_at(x, y)
        if i >= 0:
            self.selected = i
            b = self.boxes[i]
            self._drag = ("move", x - b[0], y - b[1])
        else:
            self.selected = -1
            self._drag = ("new", x, y)
        self.update()

    def drag(self, x: float, y: float):
        if self._drag is None:
            return
        kind = self._drag[0]
        if kind == "new":
            if abs(x - self._drag[1]) < review.MIN_SIDE or abs(y - self._drag[2]) < review.MIN_SIDE:
                return
            self.boxes.append([self._drag[1], self._drag[2], x, y])
            self.selected = len(self.boxes) - 1
            self._drag = ("corner", self._drag[1], self._drag[2])
        elif kind == "corner":
            self.boxes[self.selected] = [self._drag[1], self._drag[2], x, y]
        elif kind == "move":
            b = self.boxes[self.selected]
            w, h = b[2] - b[0], b[3] - b[1]
            x1 = min(1.0 - w, max(0.0, x - self._drag[1]))
            y1 = min(1.0 - h, max(0.0, y - self._drag[2]))
            self.boxes[self.selected] = [x1, y1, x1 + w, y1 + h]
        self.update()

    def release(self):
        if self._drag is None:
            return
        self._drag = None
        keep = review.tidy([self.boxes[self.selected]]) if 0 <= self.selected < len(self.boxes) else []
        self.boxes = [list(x) for x in review.tidy(self.boxes)]
        self.selected = next((i for i, x in enumerate(self.boxes) if keep and tuple(x) == keep[0]), -1)
        self.update()
        self.changed.emit()

    def delete_selected(self) -> bool:
        if not 0 <= self.selected < len(self.boxes):
            return False
        del self.boxes[self.selected]
        self.selected = -1
        self.update()
        self.changed.emit()
        return True

    def clear_boxes(self):
        self.boxes = []
        self.selected = -1
        self.update()
        self.changed.emit()

    # ---- Qt
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.pixmap is not None:
            self.press(*self.to_share(e.position()))

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.drag(*self.to_share(e.position()))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.release()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 22))
        r = self.picture_rect()
        if self.pixmap is None or self.pixmap.isNull():
            p.setPen(QColor(160, 160, 160))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "보여 줄 장면이 없습니다.")
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawPixmap(r, self.pixmap, QRectF(self.pixmap.rect()))
        if self.dimmed:
            p.fillRect(r, QColor(0, 0, 0, 140))
        for i, b in enumerate(self.boxes):
            x1, x2 = sorted((b[0], b[2]))
            y1, y2 = sorted((b[1], b[3]))
            box = QRectF(r.x() + x1 * r.width(), r.y() + y1 * r.height(), (x2 - x1) * r.width(), (y2 - y1) * r.height())
            sel = i == self.selected
            p.setPen(QPen(QColor(255, 220, 0) if sel else QColor(0, 230, 120), 3 if sel else 2))
            p.setBrush(QColor(255, 220, 0, 40) if sel else QColor(0, 230, 120, 25))
            p.drawRect(box)
            if sel:
                p.setBrush(QColor(255, 220, 0))
                for c in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
                    p.drawEllipse(QPointF(c), 5, 5)


def load_pixmap(path: str) -> Optional[QPixmap]:
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)      # np.fromfile: paths with non-ASCII letters
    except OSError:
        return None
    if img is None:
        return None
    rgb = np.ascontiguousarray(img[:, :, ::-1])
    return QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy())


class LabelReviewDialog(QDialog):
    def __init__(self, parent=None, dataset: Optional[str] = None):
        super().__init__(parent)
        self.setWindowTitle("정답 확인 - 가릴 곳 표시가 맞는지 눈으로 보기")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.base = ""
        self.part = "val"
        self.items: List[str] = []
        self.index = 0
        self._loaded: list = []                   # the boxes as they were when the image came up
        lay = QVBoxLayout(self)
        hint = QLabel("초록 상자가 프로그램이 자동으로 찾은 '가릴 곳'입니다. 맞으면 Enter(또는 스페이스), 틀리면 고친 뒤 Enter를 누르세요. "
                      "빈 곳에서 끌면 새 상자, 상자를 누르면 선택(노란색), 선택한 상자를 끌면 이동, 모서리 점을 끌면 크기 조절, Delete로 지웁니다. "
                      "판단하기 어려운 장면(장면 전환, 흐림)은 X로 빼세요. 고치거나 확인한 내용은 바로 저장되고, 창을 닫았다 열어도 이어집니다.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        lay.addWidget(hint)

        top = QHBoxLayout()
        self.ds_box = QComboBox()
        self.part_box = QComboBox()
        for k, t in PART_TEXT.items():
            self.part_box.addItem(t, k)
        self.filter_box = QComboBox()
        for k, t in FILTER_TEXT.items():
            self.filter_box.addItem(t, k)
        self.pos = QSpinBox()
        self.pos.setRange(0, 0)
        self.pos.setToolTip("몇 번째 장면인지. 숫자를 바꾸면 그 장면으로 갑니다.")
        self.total = QLabel("/ 0")
        self.stride = QSpinBox()
        self.stride.setRange(1, 100)
        self.stride.setSuffix("장씩")
        self.stride.setToolTip("한 번에 몇 장씩 넘어갈지. 이웃한 장면은 서로 비슷하므로, 예를 들어 5로 두면 다섯 장마다 하나씩만 확인해서 "
                               "영상 전체를 빨리 훑을 수 있습니다.")
        for title, w in (("자료", self.ds_box), ("종류", self.part_box), ("보기", self.filter_box), ("장면", self.pos)):
            top.addWidget(QLabel(title))
            top.addWidget(w)
        top.addWidget(self.total)
        top.addWidget(QLabel("넘기기"))
        top.addWidget(self.stride)
        top.addStretch(1)
        lay.addLayout(top)

        self.canvas = BoxCanvas()
        lay.addWidget(self.canvas, 1)
        self.status = QLabel("")
        self.status.setStyleSheet("font-weight: bold")
        self.progress = QLabel("")
        row = QHBoxLayout()
        row.addWidget(self.status, 1)
        row.addWidget(self.progress)
        lay.addLayout(row)

        btns = QHBoxLayout()
        self.prev_btn = QPushButton("◀ 이전 (A)")
        self.ok_btn = QPushButton("맞음 - 다음으로 (Enter)")
        self.ok_btn.setDefault(True)
        self.del_btn = QPushButton("선택한 상자 지우기 (Delete)")
        self.none_btn = QPushButton("가릴 곳 없음 (상자 모두 지우기)")
        self.skip_btn = QPushButton("이 장면 빼기 (X)")
        self.skip_btn.setToolTip("이 장면을 학습과 채점 모두에서 뺍니다. 나중에 '뺀 장면만' 보기에서 되돌릴 수 있습니다.")
        self.reset_btn = QPushButton("처음 상태로 되돌리기")
        self.reset_btn.setToolTip("이 장면을 자동으로 만든 정답으로 되돌리고 '아직 안 봄'으로 바꿉니다.")
        self.next_btn = QPushButton("다음 ▶ (D)")
        self.next_btn.setToolTip("확인 표시 없이 다음 장면으로 넘어갑니다. 상자를 고쳤다면 고친 내용은 저장됩니다.")
        for b in (self.prev_btn, self.ok_btn, self.del_btn, self.none_btn, self.skip_btn, self.reset_btn, self.next_btn):
            b.setAutoDefault(False)
            btns.addWidget(b)
        lay.addLayout(btns)
        self.resize(1280, 860)

        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn.clicked.connect(lambda: self.step(1))
        self.ok_btn.clicked.connect(self.confirm)
        self.del_btn.clicked.connect(self.canvas.delete_selected)
        self.none_btn.clicked.connect(self.canvas.clear_boxes)
        self.skip_btn.clicked.connect(self.exclude)
        self.reset_btn.clicked.connect(self.reset)
        self.canvas.changed.connect(self._show_status)
        for keys, fn in ((("Return", "Enter", "Space"), self.confirm), (("Delete",), self.canvas.delete_selected),
                         (("X",), self.exclude), (("A", "Left"), lambda: self.step(-1)), (("D", "Right"), lambda: self.step(1))):
            for k in keys:
                QShortcut(QKeySequence(k), self, activated=fn)

        names = [n for n in sorted(os.listdir(review.datasets_root())) if os.path.isfile(os.path.join(review.dataset_dir(n), "data.yaml"))] \
            if os.path.isdir(review.datasets_root()) else []
        self.ds_box.addItems(names)
        if dataset in names:
            self.ds_box.setCurrentText(dataset)
        self.ds_box.currentIndexChanged.connect(self.reload)
        self.part_box.currentIndexChanged.connect(self.reload)
        self.filter_box.currentIndexChanged.connect(self.reload)
        self.pos.valueChanged.connect(self._goto)
        self.reload()

    # ---- which images
    def reload(self, *_):
        self.save_if_changed()
        name = self.ds_box.currentText()
        self.base = review.dataset_dir(name) if name else ""
        self.part = self.part_box.currentData()
        doc = review.load_review(self.base) if self.base else {}
        want = self.filter_box.currentData()
        self.items = [s for s in (review.stems(self.base, self.part) if self.base else [])
                      if want == "all" or (review.state_of(doc, self.part, s) or "left") == want]
        self.index = 0
        self._sync_pos()
        self.show_current()

    def _sync_pos(self):
        self.pos.blockSignals(True)
        self.pos.setRange(1 if self.items else 0, len(self.items))
        self.pos.setValue(self.index + 1 if self.items else 0)
        self.pos.blockSignals(False)
        self.total.setText(f"/ {len(self.items)}")

    def current(self) -> Optional[str]:
        return self.items[self.index] if 0 <= self.index < len(self.items) else None

    def show_current(self):
        stem = self.current()
        if stem is None:
            self._loaded = []
            self.canvas.set_content(None, [])
        else:
            self._loaded = review.boxes_of(self.base, self.part, stem)
            excluded = review.state_of(review.load_review(self.base), self.part, stem) == "excluded"
            self.canvas.set_content(load_pixmap(review.image_path(self.base, self.part, stem)), self._loaded, dimmed=excluded)
        for b in (self.ok_btn, self.del_btn, self.none_btn, self.skip_btn, self.reset_btn):
            b.setEnabled(stem is not None)
        self._show_status()

    def _show_status(self):
        stem = self.current()
        if not self.base:
            self.status.setText("학습 자료가 없습니다. 학습 창의 '2 자료 만들기'를 먼저 하세요.")
            self.progress.setText("")
            return
        c = review.counts(self.base, self.part)
        self.progress.setText(f"확인 {c['checked']} / {c['images']}장  (그대로 {c['ok']}, 고침 {c['edited']}, 뺌 {c['excluded']}, 남음 {c['left']})")
        if stem is None:
            self.status.setText("이 보기에 해당하는 장면이 없습니다." if c["images"] else "이 자료에는 이 종류의 장면이 없습니다.")
            return
        state = review.state_of(review.load_review(self.base), self.part, stem)
        text = f"{STATE_TEXT.get(state, state)}  ·  상자 {len(self.canvas.boxes)}개"
        if self.modified():
            text += "  ·  고치는 중 (Enter를 누르거나 다른 장면으로 가면 저장)"
        self.status.setText(text)

    def modified(self) -> bool:
        return not review._same(review.tidy(self.canvas.boxes), review.tidy(self._loaded))

    # ---- actions
    def save_if_changed(self):
        """Corrections are never thrown away by moving on: a changed image counts as checked."""
        stem = self.current()
        if stem is not None and self.base and self.modified():
            review.confirm(self.base, self.part, stem, self.canvas.boxes)
            self._loaded = review.tidy(self.canvas.boxes)

    def step(self, by: int):
        if not self.items:
            return
        self.save_if_changed()
        self.index = min(len(self.items) - 1, max(0, self.index + by * self.stride.value()))
        self._sync_pos()
        self.show_current()

    def _goto(self, n: int):
        if self.items and n - 1 != self.index:
            self.save_if_changed()
            self.index = min(len(self.items) - 1, max(0, n - 1))
            self.show_current()

    def confirm(self):
        stem = self.current()
        if stem is None:
            return
        review.confirm(self.base, self.part, stem, self.canvas.boxes)
        self._loaded = review.tidy(self.canvas.boxes)
        self._advance()

    def exclude(self):
        stem = self.current()
        if stem is None:
            return
        review.exclude(self.base, self.part, stem)
        self._loaded = list(self.canvas.boxes)
        self._advance()

    def reset(self):
        stem = self.current()
        if stem is None:
            return
        if QMessageBox.question(self, "처음 상태로", "이 장면에서 고친 내용을 버리고 자동으로 만든 정답으로 되돌릴까요?") != QMessageBox.StandardButton.Yes:
            return
        review.reset(self.base, self.part, stem)
        self.show_current()

    def _advance(self):
        """After a decision: the next image. In a filtered view the list is not rebuilt (the image just decided stays where
        it was, so 'previous' still finds it)."""
        if self.index < len(self.items) - 1:
            self.index = min(len(self.items) - 1, self.index + self.stride.value())
            self._sync_pos()
            self.show_current()
        else:
            self.show_current()
            self.status.setText(self.status.text() + "  ·  마지막 장면입니다.")

    def closeEvent(self, e):
        self.save_if_changed()
        super().closeEvent(e)
