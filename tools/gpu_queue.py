"""Queue GPU jobs so they run one after the other (see src/gpu_queue.py).

    python tools/gpu_queue.py add [--name NAME] -- COMMAND ARG ...     put a job in the queue
    python tools/gpu_queue.py run [--keep-waiting]                     run the queue (leave this window open)
    python tools/gpu_queue.py list [--all]                             what is waiting / running (--all: also finished)
    python tools/gpu_queue.py status                                   who holds the GPU right now
    python tools/gpu_queue.py cancel ID                                take a waiting job out

Example - train, then compare, while you are away:
    python tools/gpu_queue.py add --name train -- .venv-train\\Scripts\\python.exe training\\train.py set1 --base training\\weights\\yolov8m.pt
    python tools/gpu_queue.py add --name eval  -- .venv\\Scripts\\python.exe training\\evaluate.py set1 C:\\moz-data\\training\\runs\\set1\\train\\model.onnx --standard -o logs\\eval_set1.json
    python tools/gpu_queue.py run

The runner is an ordinary process: it keeps going when a Claude session ends, and stops when its window is closed. Jobs are
started in the folder where `add` was called. A job that needs several hours simply holds the GPU for that long; video jobs
started from the app wait (and say so) until it is free."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import gpu_queue as q  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--name", default="")
    a.add_argument("command", nargs=argparse.REMAINDER)
    r = sub.add_parser("run")
    r.add_argument("--keep-waiting", action="store_true", help="do not stop when the queue is empty")
    r.add_argument("--once", action="store_true")
    ls = sub.add_parser("list")
    ls.add_argument("--all", action="store_true")
    sub.add_parser("status")
    c = sub.add_parser("cancel")
    c.add_argument("id")
    args = ap.parse_args(argv)

    if args.cmd == "add":
        cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not cmd:
            ap.error("give the command after --")
        job = q.add_job(cmd, args.name)
        print(f"queued {job['id']} ({job['name']}); {len(q.list_jobs(('pending',)))} waiting. Start the runner with: tools/gpu_queue.py run")
    elif args.cmd == "run":
        for j in q.stale_running_jobs():
            print(f"note: {j['id']} ({j['name']}) is marked running but its runner is gone; it is left as it is")
        n = q.run_queue(once=args.once, idle_exit=not args.keep_waiting)
        print(f"{n} job(s) run")
    elif args.cmd == "list":
        jobs = q.list_jobs(None if args.all else ("pending", "running"))
        for j in jobs:
            extra = "" if j["state"] in ("pending", "running") else f"  exit={j.get('exit_code')} {j.get('seconds')} s gpu peak {j.get('gpu_peak_mb')} MB"
            print(f"{j['id']}  {j['state']:9s} {j['name']}{extra}")
        if not jobs:
            print("nothing waiting or running" if not args.all else "no jobs")
    elif args.cmd == "status":
        h = q.GpuLock("status").holder()
        print(json.dumps({"gpu": "in use" if h else "free", "holder": h, "lock_folder": q.lock_dir(),
                          "waiting": len(q.list_jobs(("pending",))), "running": len(q.list_jobs(("running",)))}, indent=1))
    elif args.cmd == "cancel":
        print("cancelled" if q.cancel_job(args.id) else "not found or not waiting any more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
