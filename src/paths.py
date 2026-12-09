"""Where things live, for a source checkout and for the packaged (PyInstaller) application.

Packaged layout (onedir):   VideoCensor\\VideoCensor.exe          the desktop app (no console window)
                            VideoCensor\\VideoCensorWorker.exe    the processing worker (console subsystem, started hidden by the app)
                            VideoCensor\\_internal\\...            Python, libraries (read-only, replaced by every build)
                            VideoCensor\\models, logs, temp, output, input, config, ffmpeg   YOUR data, next to the exe
User data never goes into ``_internal``: it would vanish with the next build, and the bundle may be read-only.
"""
from __future__ import annotations

import os
import sys
from typing import List

WORKER_EXE = "VideoCensorWorker.exe"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_root() -> str:
    """Folder that holds models/, logs/, temp/, output/, config/: the folder of the exe when packaged, else the project folder."""
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


DATA_ROOT_ENV = "MOZ_DATA_DIR"


def data_root() -> str:
    """Folder that holds the footage and everything made from it: input/, output/, temp/ (intermediate chunks, mask caches) and
    training/ (frames, runs). By default that is app_root(), as before. It can be moved somewhere else - a faster disk, and out
    of the project folder, so that tools working in the project folder (coding agents) have no reason to open it:
        1. environment variable MOZ_DATA_DIR, or
        2. the first line of <app_root>/config/data_root.txt (a local file, not committed).
    Logs, models and settings stay under app_root()."""
    p = os.environ.get(DATA_ROOT_ENV, "").strip()
    if not p:
        try:
            with open(os.path.join(app_root(), "config", "data_root.txt"), encoding="utf-8-sig") as f:
                p = f.readline().strip()
        except OSError:
            p = ""
    return os.path.abspath(os.path.expandvars(p)) if p else app_root()


def data_dir(*parts: str) -> str:
    return os.path.join(data_root(), *parts)


TRAIN_HOME_ENV = "MOZ_TRAIN_HOME"


def train_home():
    """Folder of the source checkout that holds the training tools (training/, tools/, .venv, .venv-train), or None.
    A source checkout is its own training home. The packaged app has neither the scripts nor Ultralytics (size, licence):
    it is told where the checkout is by the environment variable MOZ_TRAIN_HOME or the first line of
    <app_root>/config/train_home.txt, and switches its training window off when there is none."""
    cands = [os.environ.get(TRAIN_HOME_ENV, "").strip()]
    try:
        with open(os.path.join(app_root(), "config", "train_home.txt"), encoding="utf-8-sig") as f:
            cands.append(f.readline().strip())
    except OSError:
        pass
    if not is_frozen():
        cands.append(app_root())
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "training", "train.py")):
            return os.path.abspath(c)
    return None


def train_python(kind: str = "app"):
    """Interpreter of the training checkout: kind "app" = the app environment (.venv: labels, datasets, evaluation, runner),
    "train" = the training environment (.venv-train: Ultralytics). None when it does not exist."""
    home = train_home()
    if not home:
        return None
    p = os.path.join(home, ".venv-train" if kind == "train" else ".venv", "Scripts" if os.name == "nt" else "bin",
                     "python.exe" if os.name == "nt" else "python")
    return p if os.path.isfile(p) else None


def worker_command() -> List[str]:
    """Command line (without arguments) that starts the processing worker."""
    if is_frozen():
        return [os.path.join(app_root(), WORKER_EXE)]
    exe = sys.executable
    if os.path.basename(exe).lower() == "pythonw.exe":          # pythonw has no usable stdout for the child
        cand = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.isfile(cand):
            exe = cand
    return [exe, os.path.join(app_root(), "censor_video.py")]


def bundled_tool_dirs() -> List[str]:
    """Places searched for ffmpeg/ffprobe before the PATH: a folder the user drops next to the application."""
    root = app_root()
    return [os.path.join(root, "ffmpeg", "bin"), os.path.join(root, "ffmpeg"), os.path.join(root, "bin")]
