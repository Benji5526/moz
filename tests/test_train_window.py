"""Training from the app: steps run as background jobs that outlive the window, and the window shows numbers only."""
import json
import os
import sys
import time

import pytest

from src import train_jobs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setenv(train_jobs.DIR_ENV, str(tmp_path / "jobs"))
    monkeypatch.setenv("MOZ_MODEL_REGISTRY", str(tmp_path / "registry"))
    monkeypatch.setenv("MOZ_DATA_DIR", str(tmp_path / "data"))
    return tmp_path


def wait_done(job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = train_jobs.read_job(job_id)
        if j and j.get("state") not in train_jobs.ACTIVE:
            return j
        time.sleep(0.2)
    raise AssertionError(f"job did not finish: {train_jobs.read_job(job_id)}")


def py(code):
    return [sys.executable, "-c", code]


def test_step_runs_detached_reports_progress_and_result(jobs):
    jid = train_jobs.new_id()
    out = train_jobs.result_path(jid)
    code = ("import json, time\n"
            "for i in range(3):\n"
            "    print('@@STEP ' + json.dumps({'done': i + 1, 'total': 3}), flush=True); print('line', i, flush=True); time.sleep(0.2)\n"
            f"json.dump({{'answer': 42}}, open(r'{out}', 'w'))\n")
    job = train_jobs.start("pair", py(code), ROOT, sys.executable, "demo", jid, {"original": "x.mp4"})
    assert job["state"] == "pending"
    done = wait_done(jid)
    assert done["state"] == "done" and done["exit_code"] == 0 and done["progress"] == {"done": 3, "total": 3}
    assert done["runner_pid"] != os.getpid()                       # a process of its own, not a thread of the app
    assert train_jobs.read_result(jid) == {"answer": 42}
    assert train_jobs.log_tail(jid) == ["line 0", "line 1", "line 2"]             # progress lines are not shown as log text
    assert train_jobs.active_job() is None and train_jobs.latest("pair", "done")["id"] == jid


def test_failure_and_stop_are_recorded(jobs):
    bad = train_jobs.start("train", py("import sys; print('boom'); sys.exit(3)"), ROOT, sys.executable)
    assert wait_done(bad["id"])["state"] == "failed" and train_jobs.read_job(bad["id"])["exit_code"] == 3
    slow = train_jobs.start("train", py("import time\nprint('started', flush=True)\ntime.sleep(60)"), ROOT, sys.executable)
    t0 = time.time()
    while train_jobs.read_job(slow["id"]).get("state") != "running" and time.time() - t0 < 30:
        time.sleep(0.1)
    assert train_jobs.active_job()["id"] == slow["id"]
    train_jobs.request_stop(slow["id"])
    assert wait_done(slow["id"], 30)["state"] == "stopped"


def test_a_job_whose_runner_vanished_is_reported_as_lost(jobs):
    job = {"id": train_jobs.new_id(), "kind": "train", "state": "running", "runner_pid": 2 ** 22 + 12345, "command": []}
    train_jobs._write(job)
    assert train_jobs.list_jobs()[0]["state"] == "lost" and train_jobs.active_job() is None


# ---- the window
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from src.app import train_steps as steps  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def finished_pair_job(tmp_path, fingerprint="f" * 32, diff=2.0):
    video = tmp_path / "orig.mp4"
    video.write_bytes(b"x")
    job = {"id": train_jobs.new_id(), "kind": "pair", "state": "done", "finished": "2026-12-09 10:00:00", "command": [],
           "meta": {"original": str(video)}}
    train_jobs._write(job)
    with open(train_jobs.result_path(job["id"]), "w", encoding="utf-8") as f:
        json.dump({"fingerprint": fingerprint, "frames_compared": 100, "frames_with_regions": 40, "regions": 55,
                   "background_difference": diff, "static_places": [], "offset": 0, "notes": []}, f)
    return job, str(video)


def test_window_lists_labelled_videos_and_remembers_their_use(jobs, app):
    from src.app.train_dialog import TrainDialog
    job, video = finished_pair_job(jobs)
    d = TrainDialog()
    assert d.videos.rowCount() == 1 and d.videos.item(0, 0).text() == "orig.mp4" and d.videos.item(0, 2).text() == "40 / 100"
    assert "잘 맞음" in d.videos.item(0, 3).text() and "잘 맞음" in d.pair_result.text() and "40개 (40%)" in d.pair_result.text()
    d.videos.cellWidget(0, 1).setCurrentIndex(1)                       # validation only
    assert steps.load_labelled()["f" * 32]["use"] == "val"
    d2 = TrainDialog()                                                # reopened later: the choice is still there
    assert d2.videos.cellWidget(0, 1).currentData() == "val"
    d2.ds_name.setText("set1")
    d2.start_dataset()
    assert "학습용으로 쓸 영상이 없습니다" in d2.error.text()            # nothing left to train on
    d2.ds_name.setText("bad name!")
    d2.start_dataset()
    assert "영문, 숫자" in d2.error.text()


def test_window_blocks_a_second_step_and_shows_the_running_one(jobs, app):
    from src.app.train_dialog import TrainDialog
    running = {"id": train_jobs.new_id(), "kind": "train", "state": "running", "runner_pid": os.getpid(), "command": [],
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "progress": {"done": 12, "total": 100, "unit": "epochs"}}
    train_jobs._write(running)
    d = TrainDialog()
    assert not d.pair_btn.isEnabled() and not d.tr_btn.isEnabled() and d.stop_btn.isEnabled()
    assert "학습: 진행 중" in d.job_title.text() and "12/100 회 반복" in d.job_title.text() and d.bar.value() == 120
    d.pair_orig.setText(__file__)
    d.pair_cens.setText(os.path.join(ROOT, "README.md"))
    d.start_pair()
    assert "다른 단계가 돌고 있습니다" in d.error.text()
    d.stop_job()
    assert os.path.isfile(train_jobs._path(running["id"], ".stop"))


def test_command_lines_and_wording(jobs):
    env = {"home": ROOT, "python_app": "PY", "python_train": "PYT", "problems": []}
    c = steps.cmd_dataset(env, "set1", ["a.mp4", "b.mp4"], ["c.mp4"], "J")
    assert c[:3] == ["PY", os.path.join(ROOT, "training", "make_dataset.py"), "set1"]
    assert c.count("--video") == 2 and c[c.index("--val-video") + 1] == "c.mp4" and c[c.index("--summary-out") + 1] == train_jobs.result_path("J")
    t = steps.cmd_train(env, "set1", "w.pt", 30, "J")
    assert t[0] == "PYT" and t[t.index("--epochs") + 1] == "30" and "--progress-json" in t
    assert "잘 안 맞음" in steps.match_text(9.5) and "대체로" in steps.match_text(4)
    text = steps.evaluate_summary_text({
        "reference": "standard NudeNet", "validation": {"split": "time_blocks", "says_something_about_other_footage": False},
        "models": {"standard NudeNet": {"missed_regions": 10, "regions": 50, "coverage_mean": 0.7, "longest_miss_run": 4, "extra_per_image": 0.1},
                   "train/model.onnx": {"missed_regions": 3, "regions": 50, "coverage_mean": 0.9, "longest_miss_run": 1, "extra_per_image": 0.2}},
        "verdicts": {"train/model.onnx": {"result": "better", "reasons": []}}})
    assert "새 모델: 놓친 영역 3/50" in text and "판정: 더 좋음" in text and "아니요 (검증용이 학습한 영상에서 나왔습니다)" in text


def test_main_window_opens_the_training_window(jobs, app):
    from src.app.main_window import MainWindow
    w = MainWindow()
    try:
        d = w.open_train_dialog()
        assert d.isVisible() and w.open_train_dialog() is d and d.tabs.count() == 5
        d.close()
    finally:
        w.close()
