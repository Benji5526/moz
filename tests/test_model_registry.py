"""Model registry: a trained model becomes the one in use only through evaluation and an explicit approval, the previous one
stays one step away, and a file that changed after registration is refused."""
import json
import os
import subprocess
import sys

import pytest

from src import model_registry as r


@pytest.fixture
def reg(tmp_path, monkeypatch):
    monkeypatch.setenv("MOZ_MODEL_REGISTRY", str(tmp_path / "registry"))
    return tmp_path


def run_dir(tmp_path, name, content=b"onnx-bytes-1"):
    d = tmp_path / name
    d.mkdir()
    (d / "model.onnx").write_bytes(content)
    (d / "model.labels.json").write_text('{"labels": ["censor"], "resolution": 640}', encoding="utf-8")
    (d / "report.json").write_text(json.dumps({"dataset": "set1", "base": "yolov8m.pt", "epochs": 3, "model": str(d / "model.onnx")}), encoding="utf-8")
    return str(d)


def report(model_id, result, reference="standard NudeNet", unseen=True):
    key = f"{model_id}/model.onnx"
    return {"reference": reference, "validation": {"says_something_about_other_footage": unseen},
            "models": {reference: {}, key: {}}, "verdicts": {key: {"result": result, "reasons": []}}}


def test_a_model_goes_through_every_step_before_it_is_used(reg):
    a = r.add_candidate(run_dir(reg, "run_a"), "a", note="first try")
    assert r.load_state()["models"]["a"]["state"] == "candidate" and r.active_id() is None
    c = r.card("a")
    assert c["onnx_sha256"] == r.sha256_of(r.model_path("a")) and c["training"]["dataset"] == "set1" and "model" not in c["training"]
    with pytest.raises(r.RegistryError):
        r.activate("a")                                            # a candidate cannot be used
    with pytest.raises(r.RegistryError):
        r.approve("a")                                             # nor approved without an evaluation
    assert r.attach_evaluation("a", report("a", "better")) == "better"
    with pytest.raises(r.RegistryError):
        r.activate("a")                                            # evaluated is not approved
    r.approve("a", "looked at the numbers")
    assert r.activate("a") is None and r.active_id() == "a"
    assert r.resolve("active") == r.model_path("a") and r.resolve("a") == r.model_path("a")
    assert r.resolve(r.model_path("a")) == r.model_path("a")       # a plain path is passed through
    with pytest.raises(r.RegistryError):
        r.reject("a")                                              # not while it is the active one
    states = [h["state"] for h in r.load_state()["models"]["a"]["history"]]
    assert states == ["candidate", "evaluated", "approved"]


def test_worse_or_no_better_is_not_approved_unless_forced_with_a_reason(reg):
    r.add_candidate(run_dir(reg, "run_b"), "b")
    assert r.attach_evaluation("b", report("b", "worse")) == "worse"
    with pytest.raises(r.RegistryError):
        r.approve("b")
    with pytest.raises(r.RegistryError):
        r.approve("b", force=True)                                 # forcing needs a reason
    r.approve("b", "only model with the fluid class", force=True)
    assert r.load_state()["models"]["b"]["history"][-1]["note"].startswith("FORCED")
    r.add_candidate(run_dir(reg, "run_c", b"other"), "c")
    r.attach_evaluation("c", report("c", "no_better"))
    r.reject("c", "no gain")
    with pytest.raises(r.RegistryError):
        r.attach_evaluation("c", report("c", "better"))             # a rejected model stays rejected


def test_switching_keeps_the_previous_model_one_step_away(reg):
    for name, content in (("a", b"1"), ("b", b"2")):
        r.add_candidate(run_dir(reg, "run_" + name, content), name)
        r.attach_evaluation(name, report(name, "better"))
        r.approve(name)
    r.activate("a")
    assert r.activate("b") == "a" and r.active_id() == "b" and r.load_state()["previous_active"] == "a"
    assert r.rollback("b misbehaved") == "a" and r.active_id() == "a" and r.load_state()["previous_active"] == "b"
    r.deactivate()
    assert r.active_id() is None
    with pytest.raises(r.RegistryError):
        r.resolve("active")
    assert r.rollback() == "a"                                      # deactivating is one step too
    rows = {m["id"]: m for m in r.overview()}
    assert rows["a"]["active"] and rows["b"]["state"] == "approved" and rows["a"]["verdict"] == "better"


def test_a_changed_file_is_refused(reg):
    r.add_candidate(run_dir(reg, "run_a"), "a")
    with pytest.raises(r.RegistryError):
        r.add_candidate(run_dir(reg, "run_same"), "again")         # the same file twice
    r.attach_evaluation("a", report("a", "better"))
    r.approve("a")
    r.activate("a")
    with open(r.model_path("a"), "ab") as f:                        # somebody swaps or damages the file
        f.write(b"x")
    with pytest.raises(r.RegistryError):
        r.resolve("active")
    with pytest.raises(r.RegistryError):
        r.verify("a")


def test_command_line_and_dialog_check(reg, tmp_path):
    root = os.path.dirname(os.path.dirname(__file__))
    tool = os.path.join(root, "tools", "model_registry.py")
    env = {**os.environ, "MOZ_MODEL_REGISTRY": str(reg / "registry")}

    def run(*a):
        return subprocess.run([sys.executable, tool, *a], capture_output=True, text=True, env=env)
    assert "candidate" in run("add", run_dir(reg, "run_a"), "--id", "a").stdout
    rep = reg / "eval.json"
    rep.write_text(json.dumps(report("a", "better")), encoding="utf-8")
    assert "verdict better" in run("evaluated", "a", str(rep)).stdout
    assert run("activate", "a").returncode == 2                     # refused: not approved yet
    assert run("approve", "a").returncode == 0 and "active model" in run("activate", "a").stdout
    assert "ACTIVE a" in run("list").stdout and run("verify").returncode == 0

    from src.app.job_runner import ProcessSettings
    from src.app.process_dialog import validate_settings
    st = ProcessSettings(output=str(tmp_path / "o.mp4"), extra_model="active")
    assert validate_settings(st, str(tmp_path / "v.mp4"), False) == []          # resolves to the registered, verified file
    r.deactivate()
    probs = validate_settings(st, str(tmp_path / "v.mp4"), False)
    assert len(probs) == 1 and "사용 중으로 지정된 모델이 없습니다" in probs[0]
