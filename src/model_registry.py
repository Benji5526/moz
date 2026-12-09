"""Trained detector models with a state, so a new model never silently replaces the one in use.

    candidate -> evaluated -> approved -> (active)        rejected is possible from any state

A model enters as a candidate (copied from a training run). It becomes "evaluated" when an evaluation report is attached
(training/evaluate.py -o ...), "approved" only by an explicit decision - refused unless the evaluation called it better
than the reference, or the decision is forced with a reason - and only an approved model can be made the active one. The
previous active model is remembered: one step back is always possible.

Layout (under <app_root>/models/registry, which is not committed):
    <id>/model.onnx, model.labels.json      what the app loads
    <id>/card.json                          where the model comes from: sha256 of the onnx, training report, dataset manifest
                                            (fingerprints of the videos, split), base weights and their hash, library versions
    <id>/evaluation.json                    the attached evaluation report
    state.json                              state and history of every model, the active one and the one before it

The app refers to the active model by the word "active" (as an extra detector model). Before a model is handed out its file is
hashed again and compared with the card: a file that was changed or swapped after registration is refused."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import List, Optional

from .paths import app_root, train_home

STATES = ("candidate", "evaluated", "approved", "rejected")
ACTIVE_WORD = "active"


class RegistryError(RuntimeError):
    pass


def registry_dir() -> str:
    # one registry for the packaged app and the source checkout: the one in the training checkout when there is one
    d = os.environ.get("MOZ_MODEL_REGISTRY") or os.path.join(train_home() or app_root(), "models", "registry")
    os.makedirs(d, exist_ok=True)
    return d


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _load_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _save_json(path: str, doc) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def load_state() -> dict:
    st = _load_json(os.path.join(registry_dir(), "state.json"), None)
    return st if st else {"version": 1, "models": {}, "active": None, "previous_active": None}


def _save_state(st: dict) -> None:
    _save_json(os.path.join(registry_dir(), "state.json"), st)


def model_dir(model_id: str) -> str:
    return os.path.join(registry_dir(), model_id)


def model_path(model_id: str) -> str:
    return os.path.join(model_dir(model_id), "model.onnx")


def card(model_id: str) -> dict:
    c = _load_json(os.path.join(model_dir(model_id), "card.json"))
    if c is None:
        raise RegistryError(f"no such model in the registry: {model_id}")
    return c


def _set(st: dict, model_id: str, state: str, note: str = "") -> None:
    m = st["models"][model_id]
    m["state"] = state
    m.setdefault("history", []).append({"state": state, "time": _now(), **({"note": note} if note else {})})


def add_candidate(run_dir: str, model_id: Optional[str] = None, note: str = "", extra: Optional[dict] = None) -> str:
    """Copy model.onnx (+ labels, training report) from a training run into the registry as a candidate. Returns its id."""
    src = os.path.join(run_dir, "model.onnx")
    labels = os.path.join(run_dir, "model.labels.json")
    if not os.path.isfile(src) or not os.path.isfile(labels):
        raise RegistryError(f"{run_dir} has no model.onnx / model.labels.json (a finished training/train.py run has both)")
    st = load_state()
    digest = sha256_of(src)
    for mid in st["models"]:
        if card(mid).get("onnx_sha256") == digest:
            raise RegistryError(f"this model file is already registered as {mid}")
    model_id = model_id or time.strftime("m%Y%m%d-%H%M%S")
    if model_id in st["models"] or model_id == ACTIVE_WORD or not model_id.replace("-", "").replace("_", "").isalnum():
        raise RegistryError(f"model id {model_id!r} is taken or not usable (letters, digits, - and _)")
    d = model_dir(model_id)
    os.makedirs(d)
    shutil.copy2(src, os.path.join(d, "model.onnx"))
    shutil.copy2(labels, os.path.join(d, "model.labels.json"))
    report = _load_json(os.path.join(run_dir, "report.json"), {}) or {}
    report.pop("model", None)                                   # a path of the training run, not of this copy
    c = {"id": model_id, "registered": _now(), "onnx_sha256": digest, "onnx_bytes": os.path.getsize(src),
         "labels": _load_json(labels, {}), "training": report, "note": note, **(extra or {})}
    _save_json(os.path.join(d, "card.json"), c)
    st["models"][model_id] = {"state": "candidate", "history": []}
    _set(st, model_id, "candidate", note)
    _save_state(st)
    return model_id


def attach_evaluation(model_id: str, report: dict, model_key: Optional[str] = None) -> str:
    """Attach an evaluate.py report. The verdict is taken from the entry whose name ends with this model's file (or model_key).
    Returns the verdict: better / no_better / worse / reference (the model was the reference itself) / unknown."""
    st = load_state()
    if model_id not in st["models"]:
        raise RegistryError(f"no such model in the registry: {model_id}")
    if st["models"][model_id]["state"] == "rejected":
        raise RegistryError(f"{model_id} was rejected; register the model again if it should be looked at once more")
    names = list(report.get("models", {}))
    key = model_key or next((n for n in names if n.replace("\\", "/").startswith(model_id + "/")), None) \
        or (names[-1] if len(names) >= 1 else None)
    verdict = "unknown"
    if key is not None:
        verdict = "reference" if key == report.get("reference") else report.get("verdicts", {}).get(key, {}).get("result", "unknown")
    _save_json(os.path.join(model_dir(model_id), "evaluation.json"),
               {"attached": _now(), "model_key": key, "verdict": verdict, "report": report})
    st["models"][model_id]["verdict"] = verdict
    st["models"][model_id]["says_something_about_other_footage"] = bool(report.get("validation", {}).get("says_something_about_other_footage"))
    _set(st, model_id, "evaluated", f"verdict: {verdict}")
    _save_state(st)
    return verdict


def approve(model_id: str, note: str = "", force: bool = False) -> None:
    st = load_state()
    m = st["models"].get(model_id)
    if m is None:
        raise RegistryError(f"no such model in the registry: {model_id}")
    if m["state"] != "evaluated" and not (force and m["state"] == "candidate"):
        raise RegistryError(f"{model_id} is {m['state']}: only an evaluated model can be approved")
    if m.get("verdict") != "better" and not force:
        raise RegistryError(f"{model_id}: the evaluation says {m.get('verdict', 'nothing')!r}, not 'better'. "
                            f"Approve it anyway only with a reason (force)")
    if force and not note:
        raise RegistryError("a forced approval needs a reason (note)")
    _set(st, model_id, "approved", ("FORCED: " if force else "") + note)
    _save_state(st)


def reject(model_id: str, note: str = "") -> None:
    st = load_state()
    if model_id not in st["models"]:
        raise RegistryError(f"no such model in the registry: {model_id}")
    if st.get("active") == model_id:
        raise RegistryError(f"{model_id} is the active model: switch to another one (or roll back) first")
    _set(st, model_id, "rejected", note)
    _save_state(st)


def verify(model_id: str) -> None:
    """Raise RegistryError unless the registered file is still the one that was registered."""
    c = card(model_id)
    p = model_path(model_id)
    if not os.path.isfile(p):
        raise RegistryError(f"{model_id}: the model file is missing ({p})")
    if sha256_of(p) != c.get("onnx_sha256"):
        raise RegistryError(f"{model_id}: the model file is not the one that was registered (sha256 differs)")


def activate(model_id: str, note: str = "") -> Optional[str]:
    """Make an approved model the active one. Returns the id of the model that was active before (kept for roll-back)."""
    st = load_state()
    m = st["models"].get(model_id)
    if m is None:
        raise RegistryError(f"no such model in the registry: {model_id}")
    if m["state"] != "approved":
        raise RegistryError(f"{model_id} is {m['state']}: only an approved model can become the active one")
    verify(model_id)
    before = st.get("active")
    if before == model_id:
        return before
    st["previous_active"], st["active"] = before, model_id
    st.setdefault("log", []).append({"time": _now(), "action": "activate", "model": model_id, "before": before, **({"note": note} if note else {})})
    _save_state(st)
    return before


def rollback(note: str = "") -> Optional[str]:
    """Back to the model that was active before (or to no trained model at all). Returns the id that is active afterwards."""
    st = load_state()
    if st.get("active") is None and st.get("previous_active") is None:
        raise RegistryError("nothing to roll back to")
    target = st.get("previous_active")
    if target is not None:
        verify(target)
    st.setdefault("log", []).append({"time": _now(), "action": "rollback", "model": target, "before": st.get("active"), **({"note": note} if note else {})})
    st["previous_active"], st["active"] = st.get("active"), target
    _save_state(st)
    return target


def deactivate(note: str = "") -> None:
    st = load_state()
    if st.get("active") is None:
        return
    st.setdefault("log", []).append({"time": _now(), "action": "deactivate", "before": st["active"], **({"note": note} if note else {})})
    st["previous_active"], st["active"] = st["active"], None
    _save_state(st)


def active_id() -> Optional[str]:
    return load_state().get("active")


def resolve(model: str) -> str:
    """Path of a detector model given as a path, as "active", or as a registry id. Registry models are verified first."""
    if model == ACTIVE_WORD:
        mid = active_id()
        if mid is None:
            raise RegistryError("no trained model is active (tools/model_registry.py activate ID)")
        verify(mid)
        return model_path(mid)
    if not os.path.isfile(model) and model in load_state()["models"]:
        verify(model)
        return model_path(model)
    return model


def overview() -> List[dict]:
    st = load_state()
    out = []
    for mid, m in sorted(st["models"].items()):
        c = _load_json(os.path.join(model_dir(mid), "card.json"), {}) or {}
        out.append({"id": mid, "state": m["state"], "active": st.get("active") == mid, "previous_active": st.get("previous_active") == mid,
                    "verdict": m.get("verdict"), "says_something_about_other_footage": m.get("says_something_about_other_footage"),
                    "registered": c.get("registered"), "dataset": (c.get("training") or {}).get("dataset"),
                    "base": (c.get("training") or {}).get("base"), "sha256": (c.get("onnx_sha256") or "")[:12]})
    return out
