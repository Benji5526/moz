"""The training window: five steps from a pair of videos to a model in use, without a terminal.

Every step runs as a background job of its own (src/train_jobs.py): closing this window or the app does not stop it, and
opening the window again shows where the job is. Only numbers are shown here - never a frame of the footage."""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from src import label_review as review
from src import model_registry as registry
from src import train_jobs

from . import train_steps as steps

VIDEO_FILTER = "영상 (*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.ts);;모든 파일 (*.*)"


def _note(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setObjectName("hint")
    return lab


class TrainDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("학습 - 내 영상으로 탐지 모델 가르치기")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.env = steps.environment()
        self._shown_result: dict = {}
        lay = QVBoxLayout(self)
        lay.addWidget(_note("이미 직접 모자이크해 둔 영상과 그 원본을 짝으로 넣으면, 어디를 가렸는지 프로그램이 배워서 다음 영상부터 스스로 찾습니다. "
                            "왼쪽 탭부터 차례로 진행하세요. 각 단계는 따로 돌기 때문에 이 창이나 프로그램을 닫아도 계속되고, 다시 열면 이어서 보입니다. "
                            "모든 과정은 이 PC 안에서만 진행됩니다."))
        self.env_label = _note("")
        self.env_label.setStyleSheet("color: #ffb86b")
        lay.addWidget(self.env_label)

        # ---- what is running now
        self.job_title = QLabel("지금 돌고 있는 작업이 없습니다.")
        self.job_title.setStyleSheet("font-weight: bold")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.stop_btn = QPushButton("멈추기")
        self.stop_btn.setToolTip("지금 돌고 있는 단계를 멈춥니다. 학습을 멈추면 그때까지의 결과는 남지만 모델은 완성되지 않습니다.")
        self.stop_btn.clicked.connect(self.stop_job)
        row = QHBoxLayout()
        row.addWidget(self.job_title, 1)
        row.addWidget(self.stop_btn)
        lay.addLayout(row)
        lay.addWidget(self.bar)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        self.log.setPlaceholderText("진행 기록")
        lay.addWidget(self.log)

        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self._build_pair()
        self._build_dataset()
        self._build_train()
        self._build_evaluate()
        self._build_models()
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #ff6b6b")
        lay.addWidget(self.error)
        self.resize(940, 820)

        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    # ------------------------------------------------------------------ small helpers
    def _path_row(self, edit: QLineEdit, title: str, save: bool = False, filt: str = VIDEO_FILTER) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        b = QPushButton("...")

        def pick():
            p, _ = QFileDialog.getOpenFileName(self, title, os.path.dirname(edit.text()) or "", filt)
            if p:
                edit.setText(p)
        b.clicked.connect(pick)
        h.addWidget(b)
        return w

    def _start(self, kind: str, build, title: str, meta: Optional[dict] = None) -> bool:
        """Start a step unless another one is running. build(job_id) -> command line."""
        self.error.setText("")
        if train_jobs.active_job() is not None:
            self.error.setText("다른 단계가 돌고 있습니다. 끝나거나 멈춘 뒤에 시작하세요.")
            return False
        if self.env["problems"] and (not self.env.get("python_app") or (kind == "train" and not self.env.get("python_train"))):
            self.error.setText(self.env["problems"][0])
            return False
        job_id = train_jobs.new_id()
        train_jobs.start(kind, build(job_id), self.env["home"], self.env["python_app"], title, job_id, meta)
        self.refresh()
        return True

    def stop_job(self):
        job = train_jobs.active_job()
        if job is not None:
            train_jobs.request_stop(job["id"])
            self.job_title.setText("멈추는 중 ...")

    # ------------------------------------------------------------------ 1. labels from a pair
    def _build_pair(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(_note("원본 영상과, 그 영상을 직접 모자이크한 영상을 고릅니다. 두 영상을 프레임마다 비교해서 달라진 자리를 '가려야 할 곳'으로 기록합니다. "
                          "두 영상은 길이와 화면 크기가 같아야 합니다(중간을 잘라 낸 편집본은 맞출 수 없습니다). "
                          "이 프로그램이 자동으로 만든 모자이크 영상은 넣지 마세요. 프로그램의 실수까지 그대로 배웁니다."))
        form = QFormLayout()
        self.pair_orig, self.pair_cens = QLineEdit(), QLineEdit()
        form.addRow("원본 영상", self._path_row(self.pair_orig, "원본 영상 고르기"))
        form.addRow("직접 모자이크한 영상", self._path_row(self.pair_cens, "모자이크한 영상 고르기"))
        v.addLayout(form)
        self.pair_btn = QPushButton("정답 만들기")
        self.pair_btn.clicked.connect(self.start_pair)
        v.addWidget(self.pair_btn)
        self.pair_result = _note("")
        v.addWidget(self.pair_result)
        v.addStretch(1)
        self.tabs.addTab(w, "1 정답 만들기")

    def start_pair(self):
        o, c = self.pair_orig.text().strip(), self.pair_cens.text().strip()
        if not os.path.isfile(o) or not os.path.isfile(c):
            self.error.setText("원본 영상과 모자이크한 영상을 둘 다 골라 주세요.")
            return
        if os.path.abspath(o) == os.path.abspath(c):
            self.error.setText("원본과 모자이크한 영상이 같은 파일입니다.")
            return
        self._start("pair", lambda jid: steps.cmd_pair(self.env, o, c, jid), "정답 만들기", {"original": o})

    # ------------------------------------------------------------------ 2. dataset
    def _build_dataset(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(_note("정답을 만든 영상들입니다. 영상마다 쓰임을 정하세요. '검증용'으로 둔 영상은 학습에 전혀 쓰지 않고, 학습한 모델이 처음 보는 "
                          "영상에서도 잘 찾는지 시험하는 데만 씁니다. 검증용 영상이 3개 이상이어야 그 시험을 믿을 수 있습니다. "
                          "영상이 적으면 전부 학습용으로 두어도 되지만, 그 경우 다른 영상에서의 성능은 알 수 없습니다."))
        self.videos = QTableWidget(0, 5)
        self.videos.setHorizontalHeaderLabels(["영상", "쓰임", "가려진 프레임", "두 영상이 맞는 정도", "정답 만든 때"])
        self.videos.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.videos.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.videos.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.videos.verticalHeader().setVisible(False)
        v.addWidget(self.videos, 1)
        form = QFormLayout()
        self.ds_name = QLineEdit("set1")
        self.ds_name.setToolTip("학습 자료 묶음의 이름입니다(영문·숫자). 같은 이름으로 다시 만들면 그 묶음에 더해집니다.")
        form.addRow("자료 이름", self.ds_name)
        v.addLayout(form)
        self.ds_btn = QPushButton("학습 자료 만들기")
        self.ds_btn.clicked.connect(self.start_dataset)
        v.addWidget(self.ds_btn)
        self.ds_result = _note("")
        v.addWidget(self.ds_result)
        self.tabs.addTab(w, "2 자료 만들기")
        self._video_rows: list = []

    def _fill_videos(self):
        doc = steps.sync_labelled()
        rows = sorted(doc.items(), key=lambda kv: kv[1].get("made") or "")
        sig = [(fp, e.get("job")) for fp, e in rows]
        if sig == self._video_rows:
            return
        self._video_rows = sig
        self.videos.setRowCount(len(rows))
        for r, (fp, e) in enumerate(rows):
            missing = "" if os.path.isfile(e.get("path", "")) else "  (파일을 찾을 수 없음)"
            self.videos.setItem(r, 0, QTableWidgetItem(os.path.basename(e.get("path", "")) + missing))
            self.videos.item(r, 0).setToolTip(e.get("path", ""))
            combo = QComboBox()
            for key, text in steps.USE_TEXT.items():
                combo.addItem(text, key)
            combo.setCurrentIndex(max(0, combo.findData(e.get("use", "train"))))
            combo.currentIndexChanged.connect(lambda _i, f=fp, c=combo: steps.set_use(f, c.currentData()))
            self.videos.setCellWidget(r, 1, combo)
            n, k = e.get("frames_compared") or 0, e.get("frames_with_regions") or 0
            self.videos.setItem(r, 2, QTableWidgetItem(f"{k} / {n}"))
            self.videos.setItem(r, 3, QTableWidgetItem(steps.match_text(e.get("background_difference")).split(".")[0]))
            self.videos.setItem(r, 4, QTableWidgetItem(e.get("made") or ""))

    def start_dataset(self):
        name = self.ds_name.text().strip()
        if not name or not name.replace("_", "").replace("-", "").isalnum():
            self.error.setText("자료 이름은 영문, 숫자, -, _ 로만 지어 주세요.")
            return
        doc = steps.load_labelled()
        train = [e["path"] for e in doc.values() if e.get("use", "train") == "train" and os.path.isfile(e.get("path", ""))]
        val = [e["path"] for e in doc.values() if e.get("use") == "val" and os.path.isfile(e.get("path", ""))]
        if not train:
            self.error.setText("학습용으로 쓸 영상이 없습니다. 먼저 '1 정답 만들기'를 하거나, 영상의 쓰임을 '학습용'으로 바꾸세요.")
            return
        self._start("dataset", lambda jid: steps.cmd_dataset(self.env, name, train, val, jid), f"학습 자료 만들기 ({name})", {"dataset": name})

    # ------------------------------------------------------------------ 3. train
    def _build_train(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(_note("학습 자료로 탐지 모델을 가르칩니다. 그래픽카드를 오래 씁니다(자료 양과 반복 횟수에 따라 수십 분에서 몇 시간). "
                          "학습하는 동안 영상 처리는 시작하지 않고 기다립니다. 이 창을 닫아도 학습은 계속됩니다."))
        form = QFormLayout()
        self.tr_name = QComboBox()
        self.tr_name.setEditable(True)
        form.addRow("학습 자료", self.tr_name)
        self.tr_base = QLineEdit(self.env.get("base_weights", ""))
        self.tr_base.setToolTip("처음부터 가르치지 않고, 이미 일반 물체를 볼 줄 아는 모델에서 시작합니다. 자료가 적을 때 꼭 필요합니다. "
                                "이 PC에 이미 있는 파일만 쓰고, 자동으로 내려받지 않습니다.")
        form.addRow("시작할 기반 모델 (.pt)", self._path_row(self.tr_base, "기반 모델 고르기", filt="가중치 파일 (*.pt)"))
        self.tr_epochs = QSpinBox()
        self.tr_epochs.setRange(1, 1000)
        self.tr_epochs.setValue(100)
        self.tr_epochs.setToolTip("자료 전체를 몇 번 반복해서 볼지 정합니다. 보통 50~150. 많다고 계속 좋아지지는 않습니다.")
        form.addRow("반복 횟수", self.tr_epochs)
        v.addLayout(form)
        self.tr_btn = QPushButton("학습 시작")
        self.tr_btn.clicked.connect(self.start_train)
        v.addWidget(self.tr_btn)
        self.tr_result = _note("")
        v.addWidget(self.tr_result)
        v.addStretch(1)
        self.tabs.addTab(w, "3 학습")

    def start_train(self):
        name, base = self.tr_name.currentText().strip(), self.tr_base.text().strip()
        if name not in steps.datasets():
            self.error.setText("그 이름의 학습 자료가 없습니다. '2 자료 만들기'를 먼저 하세요.")
            return
        if not os.path.isfile(base):
            self.error.setText("기반 모델 파일을 찾을 수 없습니다. training\\weights 폴더의 .pt 파일을 고르세요.")
            return
        self._start("train", lambda jid: steps.cmd_train(self.env, name, base, self.tr_epochs.value(), jid), f"학습 ({name})",
                    {"dataset": name, "epochs": self.tr_epochs.value()})

    # ------------------------------------------------------------------ 4. compare
    def _build_evaluate(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(_note("방금 학습한 모델과 지금 쓰는 표준 모델을 같은 검증용 이미지로 돌려 비교합니다. 가장 중요한 것은 '놓친 영역'입니다. "
                          "놓친 것이 표준 모델보다 많으면 다른 수치가 좋아도 '더 나쁨'으로 판정합니다."))
        v.addWidget(_note("검증용 이미지의 '가릴 곳' 표시는 두 영상을 비교해 자동으로 만든 것이라 틀린 것이 섞여 있습니다. '정답 확인하기'에서 "
                          "장면을 직접 보고 맞는지 확인하거나 고치면, 그 장면만으로 비교해서 믿을 수 있는 숫자를 얻을 수 있습니다."))
        self.review_btn = QPushButton("정답 확인하기 (장면을 직접 보고 고치기)...")
        self.review_btn.clicked.connect(self.open_review)
        v.addWidget(self.review_btn)
        self.review_state = _note("")
        v.addWidget(self.review_state)
        self.ev_reviewed = QCheckBox("내가 확인한 장면만으로 비교")
        self.ev_reviewed.setToolTip("켜면 '정답 확인하기'에서 확인하거나 고친 검증용 장면만 써서 비교합니다. 확인한 장면이 적으면 숫자가 크게 흔들립니다.")
        v.addWidget(self.ev_reviewed)
        self.ev_btn = QPushButton("방금 학습한 모델을 표준 모델과 비교")
        self.ev_btn.clicked.connect(self.start_evaluate)
        v.addWidget(self.ev_btn)
        self.ev_result = _note("")
        v.addWidget(self.ev_result)
        v.addStretch(1)
        self.tabs.addTab(w, "4 비교")

    def _last_trained(self) -> Optional[dict]:
        job = train_jobs.latest("train", "done")
        res = train_jobs.read_result(job["id"]) if job else None
        if not res or not os.path.isfile(os.path.join(res.get("run_dir", ""), "model.onnx")):
            return None
        return {**res, "job": job["id"], "model": os.path.join(res["run_dir"], "model.onnx")}

    def start_evaluate(self):
        t = self._last_trained()
        if t is None:
            self.error.setText("끝난 학습이 없습니다. '3 학습'을 먼저 하세요.")
            return
        reviewed = self.ev_reviewed.isChecked()
        if reviewed and not review.checked_stems(review.dataset_dir(t["dataset"]), "val"):
            self.error.setText("확인한 검증용 장면이 아직 없습니다. '정답 확인하기'에서 먼저 확인하거나, 선택을 끄고 비교하세요.")
            return
        self._start("evaluate", lambda jid: steps.cmd_evaluate(self.env, t["dataset"], t["model"], jid, reviewed),
                    f"모델 비교 ({t['dataset']})", {"train_job": t["job"], "model": t["model"], "reviewed": reviewed})

    def open_review(self):
        """The label review window, on the dataset of the last training (or the one chosen for training)."""
        from .label_review_dialog import LabelReviewDialog
        t = self._last_trained()
        self._review_dialog = LabelReviewDialog(self, (t or {}).get("dataset") or self.tr_name.currentText())
        self._review_dialog.show()
        return self._review_dialog

    def _show_review_state(self):
        t = self._last_trained()
        name = (t or {}).get("dataset") or self.tr_name.currentText()
        if not name:
            self.review_state.setText("")
            return
        c = review.counts(review.dataset_dir(name), "val")
        self.review_state.setText(f"자료 '{name}'의 검증용 {c['images']}장 중 직접 확인한 장면: {c['checked']}장 (고침 {c['edited']}, 뺌 {c['excluded']})")

    # ------------------------------------------------------------------ 5. models
    def _build_models(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(_note("학습한 모델은 바로 쓰이지 않습니다. 등록 → 승인 → '사용 중'으로 지정해야 영상 처리에 쓰입니다. "
                          "처리 설정 창의 '추가 탐지 모델' 옆 '사용 중인 학습 모델' 버튼을 누르면 여기서 사용 중으로 지정한 모델을 씁니다. "
                          "새 모델이 이상하면 '되돌리기'로 바로 직전 모델로 돌아갑니다."))
        self.models = QTableWidget(0, 5)
        self.models.setHorizontalHeaderLabels(["모델", "상태", "비교 판정", "새 영상으로 검증", "학습 자료"])
        self.models.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.models.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.models.horizontalHeaderItem(3).setToolTip("학습에 쓰지 않은 영상 3개 이상으로 비교했는가. '아니요'면 다른 영상에서도 잘 되는지는 아직 모릅니다.")
        self.models.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.models.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.models.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.models.verticalHeader().setVisible(False)
        v.addWidget(self.models, 1)
        row = QHBoxLayout()
        self.reg_btn = QPushButton("방금 학습한 모델 등록")
        self.reg_btn.setToolTip("가장 최근에 끝난 학습의 모델을 후보로 등록합니다. '4 비교'를 이미 했다면 그 결과도 함께 붙습니다.")
        self.reg_btn.clicked.connect(self.register_latest)
        self.approve_btn = QPushButton("승인")
        self.approve_btn.clicked.connect(self.approve_selected)
        self.activate_btn = QPushButton("사용 중으로 지정")
        self.activate_btn.clicked.connect(self.activate_selected)
        self.rollback_btn = QPushButton("되돌리기 (직전 모델로)")
        self.rollback_btn.clicked.connect(self.rollback)
        self.reject_btn = QPushButton("탈락")
        self.reject_btn.clicked.connect(self.reject_selected)
        for b in (self.reg_btn, self.approve_btn, self.activate_btn, self.rollback_btn, self.reject_btn):
            row.addWidget(b)
        v.addLayout(row)
        self.models_note = _note("")
        v.addWidget(self.models_note)
        self.tabs.addTab(w, "5 모델 관리")

    def _fill_models(self):
        rows = registry.overview()
        self.models.setRowCount(len(rows))
        for r, m in enumerate(rows):
            state = steps.MODEL_STATE_TEXT.get(m["state"], m["state"]) + ("  ← 사용 중" if m["active"] else ("  (직전에 쓰던 모델)" if m["previous_active"] else ""))
            unseen = "-" if m["says_something_about_other_footage"] is None else ("예" if m["says_something_about_other_footage"] else "아니요")
            for c, text in enumerate([m["id"], state, steps.VERDICT_TEXT.get(m["verdict"], "아직 비교 안 함"), unseen, str(m["dataset"] or "")]):
                it = QTableWidgetItem(text)
                it.setData(Qt.ItemDataRole.UserRole, m["id"])
                self.models.setItem(r, c, it)
        active = registry.active_id()
        self.models_note.setText(f"지금 사용 중인 학습 모델: {active}" if active else "지금 사용 중인 학습 모델이 없습니다 (표준 모델만 씁니다).")

    def _selected_model(self) -> Optional[str]:
        it = self.models.currentItem()
        if it is None:
            self.error.setText("표에서 모델을 먼저 고르세요.")
            return None
        return it.data(Qt.ItemDataRole.UserRole)

    def _registry(self, fn, *args) -> bool:
        self.error.setText("")
        try:
            fn(*args)
        except registry.RegistryError as e:
            self.error.setText(self._registry_error(str(e)))
            return False
        finally:
            self._fill_models()
        return True

    @staticmethod
    def _registry_error(text: str) -> str:
        for needle, ko in (("already registered", "이 모델은 이미 등록돼 있습니다."),
                           ("only an approved model", "승인된 모델만 사용 중으로 지정할 수 있습니다. 먼저 승인하세요."),
                           ("only an evaluated model", "비교(평가)를 거친 모델만 승인할 수 있습니다. '4 비교'를 한 뒤 다시 등록하거나 평가를 붙이세요."),
                           ("is the active model", "지금 사용 중인 모델은 탈락시킬 수 없습니다. 먼저 다른 모델로 바꾸거나 되돌리세요."),
                           ("nothing to roll back", "되돌아갈 직전 모델이 없습니다."),
                           ("not the one that was registered", "모델 파일이 등록했을 때와 다릅니다(바뀌었거나 손상됨). 쓸 수 없습니다."),
                           ("is missing", "모델 파일이 없습니다.")):
            if needle in text:
                return ko
        return text

    def register_latest(self):
        t = self._last_trained()
        if t is None:
            self.error.setText("끝난 학습이 없습니다. '3 학습'을 먼저 하세요.")
            return
        box = {}
        if not self._registry(lambda: box.setdefault("id", registry.add_candidate(t["run_dir"], note="학습 창에서 등록",
                                                                                 extra={"dataset_manifest": t.get("manifest")}))):
            return
        ev = next((j for j in reversed(train_jobs.list_jobs("evaluate")) if j.get("state") == "done"
                   and j.get("meta", {}).get("train_job") == t["job"]), None)
        rep = train_jobs.read_result(ev["id"]) if ev else None
        if rep:
            key = list(rep.get("models", {}))[-1] if rep.get("models") else None
            self._registry(registry.attach_evaluation, box["id"], rep, key)

    def approve_selected(self):
        mid = self._selected_model()
        if mid is None:
            return
        verdict = registry.load_state()["models"].get(mid, {}).get("verdict")
        if verdict == "better":
            if QMessageBox.question(self, "승인", f"{mid} 모델을 승인할까요?\n비교 판정: 더 좋음") != QMessageBox.StandardButton.Yes:
                return
            self._registry(registry.approve, mid, "학습 창에서 승인")
            return
        reason, ok = QInputDialog.getText(self, "판정이 '더 좋음'이 아닌 모델",
                                          f"{mid}의 비교 판정은 '{steps.VERDICT_TEXT.get(verdict, '아직 비교 안 함')}'입니다.\n"
                                          "그래도 승인하려면 이유를 적어 주세요 (기록에 남습니다):")
        if ok and reason.strip():
            self._registry(registry.approve, mid, reason.strip(), True)

    def activate_selected(self):
        mid = self._selected_model()
        if mid is not None:
            self._registry(registry.activate, mid, "학습 창에서 지정")

    def reject_selected(self):
        mid = self._selected_model()
        if mid is not None and QMessageBox.question(self, "탈락", f"{mid} 모델을 탈락시킬까요? 파일은 지우지 않습니다.") == QMessageBox.StandardButton.Yes:
            self._registry(registry.reject, mid, "학습 창에서 탈락")

    def rollback(self):
        if QMessageBox.question(self, "되돌리기", "직전에 쓰던 모델로 되돌릴까요?") == QMessageBox.StandardButton.Yes:
            self._registry(registry.rollback, "학습 창에서 되돌림")

    # ------------------------------------------------------------------ once a second
    def refresh(self):
        self.env_label.setText("\n".join(self.env["problems"]))
        self.env_label.setVisible(bool(self.env["problems"]))
        job = train_jobs.active_job()
        busy = job is not None
        usable = bool(self.env.get("python_app"))
        for b in (self.pair_btn, self.ds_btn, self.ev_btn):
            b.setEnabled(usable and not busy)
        self.tr_btn.setEnabled(bool(self.env.get("python_train")) and not busy)
        self.stop_btn.setEnabled(busy)
        shown = job or (train_jobs.list_jobs() or [None])[-1]
        if shown is None:
            self.job_title.setText("지금 돌고 있는 작업이 없습니다.")
            self.bar.setValue(0)
        else:
            self.job_title.setText(steps.progress_text(shown) + ("" if busy else f"   ({shown.get('finished') or ''})"))
            p = shown.get("progress") or {}
            if shown.get("state") == "done":
                self.bar.setRange(0, 1000)
                self.bar.setValue(1000)
            elif p.get("total"):
                self.bar.setRange(0, 1000)
                self.bar.setValue(int(1000 * p.get("done", 0) / p["total"]))
            elif busy:
                self.bar.setRange(0, 0)                    # no numbers yet: show that it is alive
            else:
                self.bar.setRange(0, 1000)
                self.bar.setValue(0)
            # the raw output of a step is for finding out why it failed; a finished step shows its result in its tab instead
            tail = "\n".join(train_jobs.log_tail(shown["id"])) if shown.get("state") != "done" else "끝났습니다. 결과는 아래 해당 탭에 있습니다."
            if tail != self.log.toPlainText():
                self.log.setPlainText(tail)
                self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        self._show_results()
        self._fill_videos()
        if self.tabs.currentIndex() == 3:
            self._show_review_state()
        names = steps.datasets()
        if names != [self.tr_name.itemText(i) for i in range(self.tr_name.count())]:
            cur = self.tr_name.currentText()
            self.tr_name.clear()
            self.tr_name.addItems(names)
            if cur:
                self.tr_name.setCurrentText(cur)
        if self.tabs.currentIndex() == 4 or self.models.rowCount() != len(registry.load_state()["models"]):
            self._fill_models()

    def _show_results(self):
        """The result of the last finished job of every kind (also after the app was closed in between)."""
        for kind, label, fmt in (("pair", self.pair_result, steps.pair_summary_text), ("dataset", self.ds_result, steps.dataset_summary_text),
                                 ("train", self.tr_result, steps.train_summary_text), ("evaluate", self.ev_result, steps.evaluate_summary_text)):
            job = train_jobs.latest(kind)
            if job is None or self._shown_result.get(kind) == (job["id"], job.get("state")):
                continue
            self._shown_result[kind] = (job["id"], job.get("state"))
            if job.get("state") == "done":
                res = train_jobs.read_result(job["id"])
                label.setText(fmt(res) if res else "끝났지만 결과 파일이 없습니다.")
            elif job.get("state") in ("failed", "lost"):
                label.setText("실패했습니다. 위의 진행 기록에서 마지막 줄을 확인하세요.\n" + "\n".join(train_jobs.log_tail(job["id"], 3)))
            elif job.get("state") == "stopped":
                label.setText("멈췄습니다.")
            else:
                label.setText("진행 중 ...")
