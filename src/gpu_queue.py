"""One GPU job at a time on this machine, and a small queue for jobs that should run one after the other.

Why: a video job, a training run and the test suite all want the same 12 GB card. Two at once is not twice as slow but
worse (and one of them may run out of memory), and nobody notices until both are late.

The lock: one file, machine-wide (not per project folder, so the packaged app and a source checkout share it). Whoever
creates it holds the GPU; it names the holder's process, and a lock whose process no longer exists is taken over. A process
started by a holder (the worker started by the queue runner, the workers started by the test suite) inherits the environment
variable MOZ_GPU_LOCK_HELD and does not wait for its own parent.

The queue: one JSON file per job in a folder (pending -> running -> done / failed / cancelled). A runner process takes the
oldest pending job, holds the lock while it runs, and writes the exit code, the duration and the peak GPU / process memory
back into the job file. Job files and logs hold command lines: put no footage file names into job names - the command line
itself is stored as given.

Nothing here knows about CUDA: it is bookkeeping between processes that agree to use it."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Callable, List, Optional

HELD_ENV = "MOZ_GPU_LOCK_HELD"
DIR_ENV = "MOZ_GPU_LOCK_DIR"
STATES = ("pending", "running", "done", "failed", "cancelled")


def lock_dir() -> str:
    d = os.environ.get(DIR_ENV) or os.path.join(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir(), "VideoCensor", "gpu")
    os.makedirs(d, exist_ok=True)
    return d


def _alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:  # noqa: BLE001  (cannot tell: assume it is, never steal on a guess)
        return True


def _read(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write(path: str, doc: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)


class GpuBusy(RuntimeError):
    pass


class GpuLock:
    """with GpuLock("training"): ...   Waits for the GPU (or raises GpuBusy with wait=False / after `timeout` seconds).
    on_wait(holder: dict) is called once when it has to wait; should_stop() -> bool lets a caller give up (raises GpuBusy)."""

    def __init__(self, what: str, wait: bool = True, timeout: Optional[float] = None, poll: float = 2.0,
                 on_wait: Optional[Callable[[dict], None]] = None, should_stop: Optional[Callable[[], bool]] = None):
        self.what, self.wait, self.timeout, self.poll, self.on_wait, self.should_stop = what, wait, timeout, poll, on_wait, should_stop
        self.path = os.path.join(lock_dir(), "gpu.lock")
        self.held = self.inherited = False

    def holder(self) -> Optional[dict]:
        doc = _read(self.path)
        return doc if doc and _alive(doc.get("pid", -1)) else None

    def _try(self) -> bool:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            doc = _read(self.path)
            if doc is not None and _alive(doc.get("pid", -1)):
                return False
            try:                                   # the holder is gone (killed, crashed): take the lock over
                os.remove(self.path)
            except OSError:
                return False
            return self._try()
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "what": self.what, "since": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        return True

    def acquire(self) -> "GpuLock":
        if os.environ.get(HELD_ENV):               # started by the process that holds the lock
            self.inherited = True
            return self
        t0, told = time.time(), False
        while not self._try():
            if not self.wait:
                raise GpuBusy(f"the GPU is in use: {self.holder()}")
            if not told and self.on_wait:
                self.on_wait(self.holder() or {})
                told = True
            if self.should_stop and self.should_stop():
                raise GpuBusy("gave up waiting for the GPU")
            if self.timeout is not None and time.time() - t0 > self.timeout:
                raise GpuBusy(f"waited {self.timeout:.0f} s for the GPU: {self.holder()}")
            time.sleep(self.poll)
        self.held = True
        os.environ[HELD_ENV] = str(os.getpid())    # children of this process do not wait for it
        return self

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        os.environ.pop(HELD_ENV, None)
        doc = _read(self.path)
        if doc and doc.get("pid") == os.getpid():
            try:
                os.remove(self.path)
            except OSError:
                pass

    def __enter__(self) -> "GpuLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


# ------------------------------------------------------------------ queue
def queue_dir() -> str:
    d = os.path.join(lock_dir(), "queue")
    os.makedirs(d, exist_ok=True)
    return d


def _job_path(job_id: str) -> str:
    return os.path.join(queue_dir(), job_id + ".json")


def add_job(command: List[str], name: str = "", cwd: Optional[str] = None) -> dict:
    # the id sorts by the time it was added, down to the nanosecond: jobs added in the same second keep their order
    job = {"id": time.strftime("%Y%m%d-%H%M%S-") + f"{time.time_ns() % 10 ** 9:09d}-" + uuid.uuid4().hex[:4], "name": name or os.path.basename(command[0]),
           "command": list(command), "cwd": cwd or os.getcwd(), "state": "pending", "added": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write(_job_path(job["id"]), job)
    return job


def list_jobs(states: Optional[tuple] = None) -> List[dict]:
    out = []
    for fn in sorted(os.listdir(queue_dir())):
        if fn.endswith(".json"):
            doc = _read(os.path.join(queue_dir(), fn))
            if doc and (states is None or doc.get("state") in states):
                out.append(doc)
    return out


def cancel_job(job_id: str) -> bool:
    """A pending job is taken out of the queue. A running job is not touched (stop it where it runs)."""
    doc = _read(_job_path(job_id))
    if not doc or doc.get("state") != "pending":
        return False
    doc.update(state="cancelled", finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    _write(_job_path(job_id), doc)
    return True


def _gpu_used_mb() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def run_job(job: dict, sample: float = 2.0) -> dict:
    """Run one job (the caller holds the GPU lock). Output goes to <id>.log next to the job file."""
    job.update(state="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), runner_pid=os.getpid())
    _write(_job_path(job["id"]), job)
    log_path = os.path.join(queue_dir(), job["id"] + ".log")
    t0, peak_gpu, peak_rss = time.time(), _gpu_used_mb() or 0, 0
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            p = subprocess.Popen(job["command"], cwd=job.get("cwd") or None, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, HELD_ENV: str(os.getpid())},
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                import psutil
                proc = psutil.Process(p.pid)
            except Exception:  # noqa: BLE001
                proc = None
            while p.poll() is None:
                time.sleep(sample)
                peak_gpu = max(peak_gpu, _gpu_used_mb() or 0)
                if proc is not None:
                    try:
                        rss = proc.memory_info().rss + sum(c.memory_info().rss for c in proc.children(recursive=True))
                        peak_rss = max(peak_rss, rss)
                    except Exception:  # noqa: BLE001  (the process just ended)
                        pass
            code = p.returncode
        job.update(state="done" if code == 0 else "failed", exit_code=code)
    except OSError as e:
        job.update(state="failed", exit_code=None, error=f"{type(e).__name__}: {e}")
    job.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1), log=log_path,
               gpu_peak_mb=peak_gpu or None, rss_peak_mb=round(peak_rss / 2 ** 20) if peak_rss else None)
    _write(_job_path(job["id"]), job)
    return job


def run_queue(once: bool = False, idle_exit: bool = True, poll: float = 3.0, log: Callable[[str], None] = print) -> int:
    """Take pending jobs, oldest first, one at a time, each under the GPU lock. Returns the number of jobs run.
    once: stop after one job. idle_exit: stop when nothing is pending (else keep waiting for new jobs)."""
    n = 0
    while True:
        pending = list_jobs(("pending",))
        if not pending:
            if idle_exit:
                return n
            time.sleep(poll)
            continue
        job = pending[0]
        with GpuLock("queue: " + job["name"], on_wait=lambda h: log(f"waiting for the GPU (held by {h.get('what')}, pid {h.get('pid')})")):
            fresh = _read(_job_path(job["id"]))
            if not fresh or fresh.get("state") != "pending":       # cancelled or taken while we waited
                continue
            log(f"start {job['id']} {job['name']}")
            done = run_job(fresh)
            log(f"{done['state']} {job['id']} exit={done.get('exit_code')} {done.get('seconds')} s "
                f"gpu peak {done.get('gpu_peak_mb')} MB")
        n += 1
        if once:
            return n


def stale_running_jobs() -> List[dict]:
    """Jobs marked running whose runner is gone (the machine was switched off, the runner was killed)."""
    return [j for j in list_jobs(("running",)) if not _alive(j.get("runner_pid", -1))]


if __name__ == "__main__":
    sys.exit("use tools/gpu_queue.py")
