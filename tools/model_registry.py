"""Manage trained detector models (see src/model_registry.py).

    python tools/model_registry.py add RUN_FOLDER [--id NAME] [--note TEXT]     register a finished training run as a candidate
    python tools/model_registry.py evaluated ID EVAL.json                       attach an evaluation (training/evaluate.py -o EVAL.json)
    python tools/model_registry.py approve ID [--note TEXT] [--force]           your decision; refused unless the evaluation said "better"
    python tools/model_registry.py reject ID [--note TEXT]
    python tools/model_registry.py activate ID                                  the app's "active" model from now on
    python tools/model_registry.py rollback                                     back to the model that was active before
    python tools/model_registry.py deactivate                                   no trained model in use
    python tools/model_registry.py list | show ID | verify

In the app, put the word  active  into "추가 탐지 모델" (or use --extra-model active): the job then uses whatever model is active
at that moment, after checking that the file is still the registered one. Nothing here trains, evaluates or deletes anything."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import model_registry as r  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("run_folder")
    a.add_argument("--id")
    a.add_argument("--note", default="")
    e = sub.add_parser("evaluated")
    e.add_argument("id")
    e.add_argument("report")
    e.add_argument("--model-key", help="name of this model inside the report, when it cannot be guessed")
    for name in ("approve", "reject", "activate"):
        p = sub.add_parser(name)
        p.add_argument("id")
        p.add_argument("--note", default="")
        if name == "approve":
            p.add_argument("--force", action="store_true", help="approve although the evaluation did not say 'better' (needs --note)")
    for name in ("rollback", "deactivate"):
        sub.add_parser(name).add_argument("--note", default="")
    sub.add_parser("list")
    sub.add_parser("verify")
    sub.add_parser("show").add_argument("id")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "add":
            extra = {}
            manifest = None
            run = os.path.abspath(args.run_folder)
            report = r._load_json(os.path.join(run, "report.json"), {}) or {}
            if report.get("manifest"):
                manifest = report["manifest"]
            if manifest:
                extra["dataset_manifest"] = manifest
            mid = r.add_candidate(run, args.id, args.note, extra)
            print(f"registered {mid} as a candidate ({r.model_dir(mid)})")
        elif args.cmd == "evaluated":
            with open(args.report, encoding="utf-8") as f:
                verdict = r.attach_evaluation(args.id, json.load(f), args.model_key)
            print(f"{args.id}: evaluated, verdict {verdict}")
        elif args.cmd == "approve":
            r.approve(args.id, args.note, args.force)
            print(f"{args.id}: approved")
        elif args.cmd == "reject":
            r.reject(args.id, args.note)
            print(f"{args.id}: rejected")
        elif args.cmd == "activate":
            before = r.activate(args.id, args.note)
            print(f"{args.id} is now the active model (before: {before})")
        elif args.cmd == "rollback":
            print(f"active model is now: {r.rollback(args.note)}")
        elif args.cmd == "deactivate":
            r.deactivate(args.note)
            print("no trained model is active")
        elif args.cmd == "list":
            rows = r.overview()
            for m in rows:
                mark = "ACTIVE " if m["active"] else ("before " if m["previous_active"] else "       ")
                print(f"{mark}{m['id']:22s} {m['state']:10s} verdict={m['verdict']}  unseen-footage-check={m['says_something_about_other_footage']}  "
                      f"dataset={m['dataset']}  base={m['base']}  sha256={m['sha256']}")
            if not rows:
                print("no models registered")
        elif args.cmd == "show":
            print(json.dumps({"card": r.card(args.id), "state": r.load_state()["models"].get(args.id),
                              "evaluation": r._load_json(os.path.join(r.model_dir(args.id), "evaluation.json"))}, indent=1, ensure_ascii=False))
        elif args.cmd == "verify":
            bad = 0
            for m in r.overview():
                try:
                    r.verify(m["id"])
                    print(f"ok      {m['id']}")
                except r.RegistryError as ex:
                    bad += 1
                    print(f"CHANGED {ex}")
            return 1 if bad else 0
    except r.RegistryError as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
