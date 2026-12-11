"""Training steps as background jobs that do not depend on the window that started them.

The desktop app starts a step (make labels, build a dataset, train, compare) and may be closed: the step keeps running in a
process of its own, and when the app is opened again it finds the job and shows where it is. A Claude session that ends, or
a window that is closed, must not cost hours of training.

How: every step is  <python of the training checkout> -m src.train_jobs run <job file>.  That runner starts the real
command, copies its output into <id>.log, picks up progress lines ("@@STEP {json}") and writes the state into the job file:
    pending -> running -> done | failed | stopped
Stopping is asked for with a flag file; the runner then ends the command and its children. Job files live in one folder
for the whole machine (the packaged app and a source checkout see the same jobs). They hold command lines, which include
the paths of the videos chosen for training - this folder is local to the PC and not part of the project.

GPU: the steps that need it take the machine-wide lock themselves (training/train.py, training/evaluate.py)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from typing import List, Optional

DIR_ENV = "MOZ_TRAIN_JOBS_DIR"
STEP_PREFIX = "@@STEP "
ACTIVE = ("pending", "running")


def jobs_dir() -> str:
    d = os.environ.get(DIR_ENV) or os.path.join(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir(), "VideoCensor", "train_jobs")
    os.makedirs(d, exist_ok=True)
    return d


def _path(job_id: str, ext: str = ".json") -> str:
    return os.path.join(jobs_dir(), job_id + ext)


def read_job(job_id: str) -> Optional[dict]:
    try:
        with open(_path(job_id), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write(job: dict) -> None:
    tmp = _path(job["id"], f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=1, ensure_ascii=False)
    os.replace(tmp, _path(job["id"]))


def _alive(pid) -> bool:
    try:
        import psutil
        return pid is not None and psutil.pid_exists(int(pid))
    except Exception:  # noqa: BLE001
        return True


def result_path(job_id: str) -> str:
    """Where the step is told to write its result (a JSON file the app reads when the job is done)."""
    return _path(job_id, ".result.json")


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + f"{time.time_ns() % 10 ** 9:09d}-" + uuid.uuid4().hex[:4]


def start(kind: str, command: List[str], cwd: str, runner_python: str, title: str = "", job_id: Optional[str] = None,
          meta: Optional[dict] = None) -> dict:
    """Write the job file and start its runner as a detached process. Returns the job."""
    job = {"id": job_id or new_id(), "kind": kind, "title": title or kind, "command": list(command), "cwd": cwd, "state": "pending",
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "meta": meta or {}}
    _write(job)
    flags = 0
    if os.name == "nt":                                   # no console window, and not a child that dies with the app
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
    env = {k: v for k, v in os.environ.items() if k != "MOZ_GPU_LOCK_HELD"}      # the step is not "inside" the app's GPU lock
    cmd = [runner_python, "-m", "src.train_jobs", "run", _path(job["id"])]
    kw = dict(cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    try:
        # A program that started us may hold its children in a Windows job that kills them all when it exits (seen twice: a
        # training run died the second its launcher closed). Leave that job when it lets us.
        subprocess.Popen(cmd, creationflags=flags | (0x01000000 if os.name == "nt" else 0), **kw)      # CREATE_BREAKAWAY_FROM_JOB
    except OSError:
        subprocess.Popen(cmd, creationflags=flags, **kw)
    return job


def request_stop(job_id: str) -> None:
    with open(_path(job_id, ".stop"), "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))


def list_jobs(kind: Optional[str] = None) -> List[dict]:
    """All jobs, oldest first. A job that says "running" but whose runner is gone is reported as "lost"."""
    out = []
    for fn in sorted(os.listdir(jobs_dir())):
        if fn.endswith(".json") and not fn.endswith(".result.json"):
            job = read_job(fn[:-5])
            if job and job.get("id") and job.get("kind") and (kind is None or job.get("kind") == kind):   # other files live here too
                if job.get("state") in ACTIVE and job.get("runner_pid") and not _alive(job["runner_pid"]):
                    job = {**job, "state": "lost"}
                out.append(job)
    return out


def active_job() -> Optional[dict]:
    """The step that is running right now (one at a time is the rule the app follows), or None."""
    running = [j for j in list_jobs() if j.get("state") in ACTIVE]
    return running[-1] if running else None


def latest(kind: str, state: Optional[str] = None) -> Optional[dict]:
    jobs = [j for j in list_jobs(kind) if state is None or j.get("state") == state]
    return jobs[-1] if jobs else None


def read_result(job_id: str) -> Optional[dict]:
    try:
        with open(result_path(job_id), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def log_tail(job_id: str, lines: int = 8) -> List[str]:
    try:
        with open(_path(job_id, ".log"), encoding="utf-8", errors="replace") as f:
            rows = [r.rstrip() for r in f.read().replace("\r", "\n").split("\n") if r.strip() and not r.startswith(STEP_PREFIX)]
        return rows[-lines:]
    except OSError:
        return []


def _kill_tree(pid: int) -> None:
    try:
        import psutil
        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except Exception:  # noqa: BLE001
        pass


def run(job_file: str) -> int:
    """The runner (a process of its own). Returns the exit code of the command."""
    with open(job_file, encoding="utf-8") as f:
        job = json.load(f)
    job.update(state="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), runner_pid=os.getpid(), progress=None)
    _write(job)
    stop_flag, log_path = _path(job["id"], ".stop"), _path(job["id"], ".log")
    t0 = time.time()
    stopped = False
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            p = subprocess.Popen(job["command"], cwd=job.get("cwd") or None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env={**os.environ, "PYTHONUNBUFFERED": "1"})
            job["pid"] = p.pid
            _write(job)
            import threading

            def watch():                                   # the stop flag is looked at even while the command prints nothing
                nonlocal stopped
                while p.poll() is None:
                    if os.path.exists(stop_flag):
                        stopped = True
                        _kill_tree(p.pid)
                        return
                    time.sleep(0.5)
            threading.Thread(target=watch, daemon=True).start()
            last_write = 0.0
            for line in p.stdout:
                log.write(line)
                log.flush()
                if line.startswith(STEP_PREFIX):
                    try:
                        job["progress"] = json.loads(line[len(STEP_PREFIX):])
                    except ValueError:
                        continue
                    if time.time() - last_write > 0.5:     # not on every line: the app polls once a second
                        _write(job)
                        last_write = time.time()
            code = p.wait()
        job.update(state="stopped" if stopped else ("done" if code == 0 else "failed"), exit_code=code)
    except Exception as e:  # noqa: BLE001
        code = 1
        job.update(state="failed", exit_code=None, error=f"{type(e).__name__}: {e}")
    job.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1))
    _write(job)
    try:
        os.remove(stop_flag)
    except OSError:
        pass
    return code or 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        sys.exit(run(sys.argv[2]))
    sys.exit("usage: python -m src.train_jobs run JOB_FILE")
