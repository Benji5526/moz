"""Checking the labels of a training dataset by eye (no Qt here: files and the record of what was checked).

The labels of a dataset made from a pair of videos come from a comparison of the two files: nobody has looked at them. A
model can only be judged against regions somebody has confirmed, so the review window (src/app/label_review_dialog.py) shows
each image with its boxes and the user says "right", corrects the boxes, or takes the image out.

In the dataset folder (training/data/NAME, never committed):
  review.json                      {"version": 1, "val": {stem: {"state": "ok" | "edited" | "excluded", "at": time}}, "train": {...}}
  labels_auto/<part>/<stem>.txt    the label file as it was before its first correction (so a correction can be undone)
  excluded/{images,labels}/<part>/ images taken out, with their label files: neither training nor a comparison sees them

Boxes here are (x1, y1, x2, y2) as shares of the picture (0..1); the label files are YOLO lines "0 cx cy w h"."""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Dict, List, Optional, Tuple

from .paths import data_dir

VERSION = 1
PARTS = ("val", "train")
CHECKED = ("ok", "edited")              # states that mean: somebody looked, and the label file is what they want
Box = Tuple[float, float, float, float]
MIN_SIDE = 0.004                        # a box thinner than this share of the picture is a slip of the mouse


def datasets_root() -> str:
    return data_dir("training", "data")


def dataset_dir(name: str) -> str:
    return os.path.join(datasets_root(), name)


def _review_path(base: str) -> str:
    return os.path.join(base, "review.json")


def load_review(base: str) -> dict:
    try:
        with open(_review_path(base), encoding="utf-8") as f:
            doc = json.load(f)
        if doc.get("version") == VERSION:
            for p in PARTS:
                doc.setdefault(p, {})
            return doc
    except (OSError, ValueError):
        pass
    return {"version": VERSION, **{p: {} for p in PARTS}}


def _save_review(base: str, doc: dict) -> None:
    tmp = _review_path(base) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, _review_path(base))


def _paths(base: str, part: str, stem: str) -> dict:
    return {"image": os.path.join(base, "images", part, stem + ".jpg"), "label": os.path.join(base, "labels", part, stem + ".txt"),
            "auto": os.path.join(base, "labels_auto", part, stem + ".txt"),
            "x_image": os.path.join(base, "excluded", "images", part, stem + ".jpg"),
            "x_label": os.path.join(base, "excluded", "labels", part, stem + ".txt")}


def stems(base: str, part: str) -> List[str]:
    """Every image of the part, the excluded ones too (they can be brought back), in the order of the footage."""
    found = set()
    for d in (os.path.join(base, "images", part), os.path.join(base, "excluded", "images", part)):
        try:
            found.update(os.path.splitext(f)[0] for f in os.listdir(d) if f.lower().endswith(".jpg"))
        except OSError:
            pass
    return sorted(found)


def state_of(doc: dict, part: str, stem: str) -> Optional[str]:
    return (doc.get(part, {}).get(stem) or {}).get("state")


def image_path(base: str, part: str, stem: str) -> str:
    p = _paths(base, part, stem)
    return p["image"] if os.path.isfile(p["image"]) else p["x_image"]


def read_boxes(path: str) -> List[Box]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                v = line.split()
                if len(v) >= 5:
                    cx, cy, w, h = (float(x) for x in v[1:5])
                    out.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    except (OSError, ValueError):
        pass
    return out


def tidy(boxes) -> List[Box]:
    """Inside the picture, corners in order, slips of the mouse dropped."""
    out = []
    for b in boxes:
        x1, x2 = sorted((min(1.0, max(0.0, b[0])), min(1.0, max(0.0, b[2]))))
        y1, y2 = sorted((min(1.0, max(0.0, b[1])), min(1.0, max(0.0, b[3]))))
        if x2 - x1 >= MIN_SIDE and y2 - y1 >= MIN_SIDE:
            out.append((x1, y1, x2, y2))
    return out


def write_boxes(path: str, boxes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(f"0 {(b[0] + b[2]) / 2:.6f} {(b[1] + b[3]) / 2:.6f} {b[2] - b[0]:.6f} {b[3] - b[1]:.6f}" for b in boxes))
    os.replace(tmp, path)


def boxes_of(base: str, part: str, stem: str) -> List[Box]:
    p = _paths(base, part, stem)
    return read_boxes(p["label"] if os.path.isfile(p["image"]) else p["x_label"])


def _same(a, b) -> bool:
    return len(a) == len(b) and all(abs(x - y) < 1e-5 for p, q in zip(a, b) for x, y in zip(p, q))


def _move(src: str, dst: str) -> None:
    if os.path.isfile(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.replace(src, dst)


def _include(base: str, part: str, stem: str) -> None:
    p = _paths(base, part, stem)
    _move(p["x_image"], p["image"])
    _move(p["x_label"], p["label"])


def confirm(base: str, part: str, stem: str, boxes) -> str:
    """The user has looked at the image and these are the regions. Returns the state recorded: "ok" when the label file
    already said so, "edited" when it had to be changed (the automatic label file is kept the first time)."""
    _include(base, part, stem)
    p = _paths(base, part, stem)
    boxes = tidy(boxes)
    doc = load_review(base)
    changed = not _same(boxes, read_boxes(p["label"]))
    if changed:
        if not os.path.isfile(p["auto"]):
            os.makedirs(os.path.dirname(p["auto"]), exist_ok=True)
            if os.path.isfile(p["label"]):
                shutil.copyfile(p["label"], p["auto"])
            else:
                write_boxes(p["auto"], [])
        write_boxes(p["label"], boxes)
    state = "edited" if changed or state_of(doc, part, stem) == "edited" or os.path.isfile(p["auto"]) else "ok"
    doc[part][stem] = {"state": state, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _save_review(base, doc)
    return state


def exclude(base: str, part: str, stem: str) -> None:
    """Take the image out (it cannot be labelled properly: a cut between scenes, a blur, something unclear)."""
    p = _paths(base, part, stem)
    _move(p["image"], p["x_image"])
    _move(p["label"], p["x_label"])
    doc = load_review(base)
    doc[part][stem] = {"state": "excluded", "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _save_review(base, doc)


def reset(base: str, part: str, stem: str) -> None:
    """Back to how the dataset was made: the automatic label file, the image in use, not checked."""
    _include(base, part, stem)
    p = _paths(base, part, stem)
    if os.path.isfile(p["auto"]):
        os.replace(p["auto"], p["label"])
    doc = load_review(base)
    doc[part].pop(stem, None)
    _save_review(base, doc)


def counts(base: str, part: str) -> Dict[str, int]:
    doc = load_review(base)
    all_stems = stems(base, part)
    states = [state_of(doc, part, s) for s in all_stems]
    return {"images": len(all_stems), "ok": states.count("ok"), "edited": states.count("edited"), "excluded": states.count("excluded"),
            "checked": sum(1 for s in states if s in CHECKED), "left": states.count(None)}


def checked_stems(base: str, part: str = "val") -> set:
    doc = load_review(base)
    return {s for s, e in doc.get(part, {}).items() if (e or {}).get("state") in CHECKED}
