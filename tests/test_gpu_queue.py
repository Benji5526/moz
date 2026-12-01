"""GPU lock and job queue (src/gpu_queue.py): one GPU job at a time, jobs in order, results recorded. No GPU is touched here."""
import json
import os
import subprocess
import sys

import pytest

from src import gpu_queue as q


@pytest.fixture
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv(q.DIR_ENV, str(tmp_path / "gpu"))          # a lock folder of its own ...
    monkeypatch.delenv(q.HELD_ENV, raising=False)                 # ... and not "inside" the test suite's lock
    return tmp_path


def test_second_job_is_refused_or_waits_until_the_first_is_done(clean):
    a = q.GpuLock("first").acquire()
    assert a.held and q.GpuLock("x").holder()["what"] == "first"
    os.environ.pop(q.HELD_ENV)                                    # pretend to be an unrelated process
    with pytest.raises(q.GpuBusy):
        q.GpuLock("second", wait=False).acquire()
    told = []
    with pytest.raises(q.GpuBusy):
        q.GpuLock("second", timeout=0.3, poll=0.1, on_wait=told.append).acquire()
    assert told and told[0]["what"] == "first"
    with pytest.raises(q.GpuBusy):                                # a caller can give up (cancel button)
        q.GpuLock("second", poll=0.1, should_stop=lambda: True).acquire()
    a.release()
    assert q.GpuLock("x").holder() is None
    with q.GpuLock("second", wait=False) as b:
        assert b.held
    assert q.GpuLock("x").holder() is None


def test_lock_of_a_dead_process_is_taken_over(clean):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    with open(os.path.join(q.lock_dir(), "gpu.lock"), "w", encoding="utf-8") as f:
        json.dump({"pid": p.pid, "what": "crashed job", "since": "earlier"}, f)
    assert q.GpuLock("x").holder() is None                        # nobody alive holds it
    with q.GpuLock("next", wait=False) as lock:
        assert lock.held and q.GpuLock("x").holder()["what"] == "next"


def test_child_of_the_holder_does_not_wait_for_its_parent(clean):
    with q.GpuLock("parent"):
        code = "from src import gpu_queue as q\nl = q.GpuLock('child', wait=False).acquire()\nprint(l.inherited, l.held)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))
        assert out.stdout.split() == ["True", "False"], out.stderr[-300:]
        assert q.GpuLock("x").holder()["what"] == "parent"        # and the child did not release it


def test_queue_runs_jobs_in_order_and_records_the_outcome(clean):
    out = clean / "order.txt"
    one = q.add_job([sys.executable, "-c", f"open(r'{out}', 'a').write('1')"], "first")
    two = q.add_job([sys.executable, "-c", f"open(r'{out}', 'a').write('2'); raise SystemExit(5)"], "second")
    three = q.add_job([sys.executable, "-c", f"open(r'{out}', 'a').write('3')"], "third")
    assert q.cancel_job(three["id"]) and not q.cancel_job("nope")
    assert [j["name"] for j in q.list_jobs(("pending",))] == ["first", "second"]
    lines = []
    assert q.run_queue(log=lines.append) == 2
    assert out.read_text() == "12"                                # in order; the cancelled one did not run
    jobs = {j["name"]: j for j in q.list_jobs()}
    assert jobs["first"]["state"] == "done" and jobs["first"]["exit_code"] == 0 and jobs["first"]["seconds"] >= 0
    assert jobs["second"]["state"] == "failed" and jobs["second"]["exit_code"] == 5
    assert jobs["third"]["state"] == "cancelled"
    assert os.path.isfile(jobs["first"]["log"]) and q.GpuLock("x").holder() is None
    assert any("start" in ln and "first" in ln for ln in lines)
    assert q.run_queue(log=lines.append) == 0                     # nothing left


def test_job_started_by_the_runner_inherits_the_lock(clean):
    marker = clean / "seen.txt"
    code = f"import os; open(r'{marker}', 'w').write(os.environ.get('{q.HELD_ENV}', 'missing'))"
    q.add_job([sys.executable, "-c", code], "probe")
    assert q.run_queue(log=lambda s: None) == 1
    assert marker.read_text() not in ("missing", "")


def test_command_line_tool(clean):
    tool = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools", "gpu_queue.py")
    env = {**os.environ, q.DIR_ENV: str(clean / "gpu")}
    env.pop(q.HELD_ENV, None)

    def run(*a):
        return subprocess.run([sys.executable, tool, *a], capture_output=True, text=True, env=env)
    assert "queued" in run("add", "--name", "hello", "--", sys.executable, "-c", "print('hi')").stdout
    assert "hello" in run("list").stdout and '"gpu": "free"' in run("status").stdout
    assert "1 job(s) run" in run("run").stdout
    assert "nothing waiting" in run("list").stdout and "done" in run("list", "--all").stdout


def test_video_job_waits_for_the_gpu_says_so_and_then_runs(clean, video):
    root = os.path.dirname(os.path.dirname(__file__))
    lock = q.GpuLock("somebody else's job").acquire()
    env = {**os.environ, q.DIR_ENV: str(clean / "gpu")}
    env.pop(q.HELD_ENV, None)                                     # the worker is not our child as far as the lock goes
    p = subprocess.Popen([sys.executable, os.path.join(root, "censor_video.py"), video, "--progress-json", "-o", str(clean / "o.mp4"),
                          "--work-dir", str(clean / "w"), "--log-dir", str(clean / "l"), "--max-frames", "40", "--chunk-size", "40",
                          "--analysis-width", "320", "--nudenet-device", "cpu", "--encoder", "libx264", "--preset", "ultrafast"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=env, cwd=root)
    events = []
    try:
        for line in p.stdout:
            if line.startswith("@@PROGRESS "):
                events.append(json.loads(line[len("@@PROGRESS "):]))
                if events[-1].get("stage") == "waiting_gpu":
                    assert p.poll() is None                       # it waits; it has not started loading models
                    lock.release()
        assert p.wait(timeout=120) == 0
    finally:
        lock.release()
        if p.poll() is None:
            p.kill()
    stages = [e.get("stage") for e in events if e.get("event") == "stage"]
    assert stages.index("waiting_gpu") < stages.index("loading_models")
    assert any(e.get("event") == "warning" and "somebody else's job" in e.get("text", "") for e in events)
    assert events[-1]["event"] == "finished" and events[-1]["exit_code"] == 0
    assert q.GpuLock("x").holder() is None                        # released when the worker exited
