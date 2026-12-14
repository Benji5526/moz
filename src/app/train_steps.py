"""What the training window runs and how it words the results (no Qt here: command lines, the list of labelled videos, texts)."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

from src import train_jobs
from src.paths import data_dir, train_home, train_python

KIND_TEXT = {"pair": "정답 만들기", "dataset": "학습 자료 만들기", "train": "학습", "evaluate": "모델 비교"}
STATE_TEXT = {"pending": "시작하는 중", "running": "진행 중", "done": "끝남", "failed": "실패", "stopped": "멈춤",
              "lost": "끊김 (실행하던 프로세스가 사라졌습니다)"}
VERDICT_TEXT = {"better": "더 좋음", "no_better": "차이 없음", "worse": "더 나쁨", "reference": "기준 모델", "unknown": "판정 없음"}
MODEL_STATE_TEXT = {"candidate": "후보", "evaluated": "평가됨", "approved": "승인됨", "rejected": "탈락"}
USE_TEXT = {"train": "학습용", "val": "검증용 (학습에 쓰지 않음)", "skip": "쓰지 않음"}


def environment() -> dict:
    """What is there to train with. `problems` is empty when every step can run."""
    home = train_home()
    env = {"home": home, "python_app": train_python("app"), "python_train": train_python("train"), "problems": []}
    if not home:
        env["problems"].append("학습 도구가 있는 프로젝트 폴더를 찾지 못했습니다. 이 프로그램 폴더의 config\\train_home.txt 첫 줄에 "
                               "프로젝트 폴더 경로(예: D:\\github\\moz)를 적어 주세요.")
        return env
    if not env["python_app"]:
        env["problems"].append(f"{home}\\.venv 의 파이썬을 찾지 못했습니다.")
    if not env["python_train"]:
        env["problems"].append(f"학습 전용 환경({home}\\.venv-train)이 없습니다. 학습 단계는 쓸 수 없고, 정답 만들기와 자료 만들기는 됩니다.")
    env["base_weights"] = default_base(home)
    return env


def default_base(home: str) -> str:
    d = os.path.join(home, "training", "weights")
    try:
        found = sorted(f for f in os.listdir(d) if f.endswith(".pt"))
    except OSError:
        found = []
    return os.path.join(d, found[0]) if found else ""


# ------------------------------------------------------------------ command lines (each writes its result to result_path(job))
def cmd_pair(env: dict, original: str, censored: str, job_id: str) -> List[str]:
    return [env["python_app"], os.path.join(env["home"], "tools", "pair_labels.py"), original, censored, "--progress-json",
            "--summary-out", train_jobs.result_path(job_id)]


def cmd_dataset(env: dict, name: str, train_videos: List[str], val_videos: List[str], job_id: str) -> List[str]:
    cmd = [env["python_app"], os.path.join(env["home"], "training", "make_dataset.py"), name, "--progress-json",
           "--summary-out", train_jobs.result_path(job_id)]
    for v in train_videos:
        cmd += ["--video", v]
    for v in val_videos:
        cmd += ["--val-video", v]
    return cmd


def cmd_train(env: dict, name: str, base: str, epochs: int, job_id: str) -> List[str]:
    return [env["python_train"], os.path.join(env["home"], "training", "train.py"), name, "--base", base, "--epochs", str(int(epochs)),
            "--progress-json", "--report-out", train_jobs.result_path(job_id)]


def cmd_evaluate(env: dict, name: str, model: str, job_id: str, reviewed: bool = False) -> List[str]:
    cmd = [env["python_app"], os.path.join(env["home"], "training", "evaluate.py"), name, model, "--standard",
           "-o", train_jobs.result_path(job_id)]
    if reviewed:                               # only the images whose regions somebody has confirmed by eye
        cmd.append("--reviewed")
    big = os.path.join(env["home"], "models", "640m.onnx")
    if os.path.isfile(big):                    # compare against the better of the standard models when it is there
        cmd += ["--standard-model", big, "--standard-res", "640"]
    return cmd


# ------------------------------------------------------------------ videos that have labels
def labelled_path() -> str:
    return os.path.join(train_jobs.jobs_dir(), "labelled.json")


def load_labelled() -> Dict[str, dict]:
    try:
        with open(labelled_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_labelled(doc: dict) -> None:
    tmp = labelled_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    os.replace(tmp, labelled_path())


def sync_labelled() -> Dict[str, dict]:
    """Every finished "make labels" job adds its original video to the list (fingerprint -> path, numbers, chosen use).
    Safe to call again and again; a use the user chose is kept."""
    doc = load_labelled()
    changed = False
    for job in train_jobs.list_jobs("pair"):
        if job.get("state") != "done":
            continue
        res = train_jobs.read_result(job["id"])
        if not res or not res.get("fingerprint"):
            continue
        fp = res["fingerprint"]
        entry = doc.get(fp, {})
        if entry.get("job") == job["id"]:
            continue
        doc[fp] = {"path": job.get("meta", {}).get("original", entry.get("path", "")), "job": job["id"], "use": entry.get("use", "train"),
                   "made": job.get("finished"), "frames_compared": res.get("frames_compared"),
                   "frames_with_regions": res.get("frames_with_regions"), "background_difference": res.get("background_difference"),
                   "static_places": len(res.get("static_places") or [])}
        changed = True
    if changed:
        _save_labelled(doc)
    return doc


def set_use(fingerprint: str, use: str) -> None:
    doc = load_labelled()
    if fingerprint in doc and use in USE_TEXT:
        doc[fingerprint]["use"] = use
        _save_labelled(doc)


def datasets() -> List[str]:
    d = data_dir("training", "data")
    try:
        return sorted(n for n in os.listdir(d) if os.path.isfile(os.path.join(d, n, "data.yaml")))
    except OSError:
        return []


# ------------------------------------------------------------------ wording
def match_text(background_difference) -> str:
    """How well the two videos line up, from the typical pixel difference outside the mosaicked places (0-255). The limits
    are rules of thumb, not measurements."""
    if background_difference is None:
        return "알 수 없음"
    v = float(background_difference)
    if v <= 3:
        return f"잘 맞음 (배경 차이 {v:g})"
    if v <= 6:
        return f"대체로 맞음 (배경 차이 {v:g}). 화질 차이가 좀 있는 정도입니다"
    return f"잘 안 맞음 (배경 차이 {v:g}). 길이가 다르게 편집됐거나 색을 고친 영상일 수 있습니다. 이 정답은 믿기 어렵습니다"


def pair_summary_text(res: dict) -> str:
    n, k = res.get("frames_compared") or 0, res.get("frames_with_regions") or 0
    lines = [f"두 영상이 맞는 정도: {match_text(res.get('background_difference'))}",
             f"비교한 프레임 {n}개 중 가려진 곳이 있는 프레임 {k}개 ({100 * k / n:.0f}%)" if n else "비교한 프레임이 없습니다",
             f"가려진 영역 {res.get('regions', 0)}개"]
    al, segs = res.get("alignment") or {}, res.get("segments") or []
    if al.get("cut") and len(segs) >= 2:
        lines.append(f"두 영상의 길이가 달랐습니다. 중간(원본 {segs[0]['first'] + segs[0]['frames']}번째 프레임 근처)에서 "
                     f"{abs(al.get('cut_frames') or 0)}프레임이 {'빠져' if (al.get('cut_frames') or 0) > 0 else '더 들어가'} 있어서, 앞뒤 두 구간으로 나눠 맞췄습니다")
    elif res.get("offset"):
        lines.append(f"두 영상이 {abs(res['offset'])}프레임 어긋나 있어서 맞춰서 비교했습니다")
    geo = res.get("geometry") or {}
    if geo.get("corrected"):
        lines.append(f"모자이크한 영상의 화면이 원본보다 {abs(1 / geo['scale'] - 1) * 100:.1f}% {'확대' if geo['scale'] < 1 else '축소'}돼 있어서 "
                     "크기와 위치를 맞춘 뒤 비교했습니다")
        if (geo.get("scale_spread") or 0) > 0.004:
            lines.append("주의: 확대 정도가 영상 중간에 바뀝니다. 그런 구간의 정답은 어긋날 수 있습니다")
    if res.get("frames_colour_fitted"):
        lines.append(f"색이 다르게 보정된 프레임 {res['frames_colour_fitted']}개는 색을 맞춘 뒤 비교했습니다")
    if (res.get("step") or 1) > 1:
        lines.append(f"{res['step']}프레임마다 한 장씩 비교했습니다 (이웃한 프레임은 거의 같아서 학습에는 차이가 없습니다)")
    if al and al.get("confident") is False:
        lines.append("주의: 영상의 처음이나 끝이 거의 움직임이 없는 장면이라, 두 영상을 정확히 맞췄는지 확신하기 어렵습니다")
    for i, sg in enumerate(segs):
        if len(segs) > 1 and sg.get("difference") is not None and sg["difference"] > 6:
            lines.append(f"주의: {i + 1}번째 구간은 잘 안 맞습니다 (배경 차이 {sg['difference']:g}). 잘린 곳이 더 있을 수 있습니다")
    if res.get("frames_skipped_global_change"):
        lines.append(f"화면 대부분이 달라서 건너뛴 프레임 {res['frames_skipped_global_change']}개 (색 보정이나 화면 전환 효과일 수 있습니다)")
    if res.get("static_places"):
        lines.append(f"영상 내내 같은 자리에서 달라진 곳 {len(res['static_places'])}군데: 로고·자막이거나, 움직이지 않는 대상입니다. 그대로 정답에 넣었습니다")
    for note in res.get("notes") or []:
        lines.append("참고: " + str(note))
    return "\n".join(lines)


def dataset_summary_text(res: dict) -> str:
    tr, va = res.get("train", {}), res.get("val", {})
    lines = [f"학습용 이미지 {tr.get('images', 0)}장 (가려진 영역 {tr.get('boxes', 0)}개, 아무것도 없는 장면 {tr.get('background_images', 0)}장)",
             f"검증용 이미지 {va.get('images', 0)}장 (가려진 영역 {va.get('boxes', 0)}개)"]
    if res.get("split") == "holdout_videos":
        n = len((res.get("manifest") or {}).get("val_videos", []))
        lines.append(f"검증용은 학습에 쓰지 않은 영상 {n}개입니다." + ("" if n >= 3 else " 3개 미만이라 '다른 영상에서도 잘 되는지'는 아직 말하기 어렵습니다."))
    else:
        lines.append("검증용이 학습용과 같은 영상에서 나왔습니다. 학습이 제대로 됐는지만 볼 수 있고, 다른 영상에서의 성능은 알 수 없습니다.")
    if not tr.get("images") or not va.get("images"):
        lines.append("한쪽이 비어 있습니다. 이대로는 학습하거나 평가할 수 없습니다.")
    return "\n".join(lines)


def train_summary_text(res: dict) -> str:
    ran, planned = res.get("epochs_run"), res.get("epochs")
    early = f"{planned}회 중 {ran}회에서 멈춤: 더 돌려도 나아지지 않아서" if ran and planned and ran < planned else f"{planned}회 반복"
    return (f"학습이 끝났습니다 ({early}, 기반 {res.get('base')}).\n"
            f"학습 도구가 잰 값: 정밀도 {res.get('precision', 0):.2f}, 재현율 {res.get('recall', 0):.2f}. "
            f"이 값만으로 판단하지 말고 '4 비교'에서 표준 모델과 비교하세요.")


def evaluate_summary_text(res: dict) -> str:
    models = res.get("models", {})
    names = list(models)
    if not names:
        return "비교 결과가 없습니다."
    lines = []
    for n in names:
        m = models[n]
        who = "표준 모델" if n == res.get("reference") else "새 모델"
        cov = "-" if m.get("coverage_mean") is None else f"{100 * m['coverage_mean']:.0f}%"
        lines.append(f"{who}: 놓친 영역 {m.get('missed_regions')}/{m.get('regions')}, 덮은 비율 {cov}, "
                     f"가장 길게 연달아 놓친 프레임 {m.get('longest_miss_run')}, 쓸데없는 상자 이미지당 {m.get('extra_per_image')}개")
    for n, v in (res.get("verdicts") or {}).items():
        lines.append(f"판정: {VERDICT_TEXT.get(v.get('result'), v.get('result'))}" + ("" if not v.get("reasons") else " - " + "; ".join(reason_text(r) for r in v["reasons"])))
    truth = res.get("truth")
    if truth:
        lines.append(review_text(truth))
    val = res.get("validation") or {}
    lines.append("이 결과로 다른 영상에서도 잘 된다고 말할 수 있는가: " + ("예" if val.get("says_something_about_other_footage") else
                 "아니요 (" + {"time_blocks": "검증용이 학습한 영상에서 나왔습니다", "unknown": "검증 방식이 기록돼 있지 않습니다"}.get(
                     val.get("split"), f"학습에 쓰지 않은 영상이 {val.get('unseen_videos', 0)}개뿐입니다") + ")"))
    return "\n".join(lines)


def review_text(truth: dict) -> str:
    """How far the regions the models were judged against can be trusted."""
    n, of = truth.get("checked_by_eye", 0), truth.get("images", 0)
    if truth.get("used") == "checked images only":
        return f"채점 기준: 직접 확인한 장면 {n}장만 썼습니다 (그중 고친 장면 {truth.get('corrected', 0)}장)."
    if not n:
        return "채점 기준: 자동으로 만든 정답 그대로입니다. 아무도 눈으로 확인하지 않았으므로 숫자를 그대로 믿기 어렵습니다."
    return f"채점 기준: 검증용 {of}장 전부 (그중 직접 확인한 장면은 {n}장). 확인한 장면만으로 비교하려면 아래 선택을 켜세요."


def reason_text(reason: str) -> str:
    """The evaluation's reasons are written in English for the logs; the window shows them in Korean."""
    import re
    for pattern, ko in (
            (r"misses more regions \((\d+) > (\d+)\)", "놓친 영역이 더 많음 (새 모델 {0}, 기준 {1})"),
            (r"longer stretch with a miss \((\d+) > (\d+) .*\)", "연달아 놓친 구간이 더 김 (새 모델 {0}프레임, 기준 {1}프레임)"),
            (r"covers less of the regions \(([\d.]+) < ([\d.]+)\)", "영역을 덮는 비율이 낮음 (새 모델 {0}, 기준 {1})"),
            (r"too many extra boxes \(([\d.]+) per image, reference ([\d.]+), allowed \+([\d.]+)\)",
             "쓸데없는 상자가 너무 많음 (이미지당 {0}개, 기준 {1}개, 허용 +{2})"),
            (r"no fewer misses, no more coverage, no shorter miss runs", "놓친 수, 덮는 비율, 연달아 놓친 길이 어느 것도 나아지지 않음")):
        m = re.fullmatch(pattern, reason.strip())
        if m:
            return ko.format(*m.groups())
    return reason


def progress_text(job: dict) -> str:
    p = job.get("progress") or {}
    unit = {"epochs": "회 반복", "videos": "번째 영상"}.get(p.get("unit"), "프레임")
    head = f"{KIND_TEXT.get(job.get('kind'), job.get('kind'))}: {STATE_TEXT.get(job.get('state'), job.get('state'))}"
    if p.get("total"):
        head += f"  ({p.get('done', 0)}/{p['total']} {unit})"
    if job.get("started") and job.get("state") in train_jobs.ACTIVE:
        try:
            secs = time.time() - time.mktime(time.strptime(job["started"], "%Y-%m-%d %H:%M:%S"))
            head += f"  경과 {int(secs // 60)}분 {int(secs % 60)}초"
        except ValueError:
            pass
    return head
