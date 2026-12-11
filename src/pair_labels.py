"""Labels from a pair of videos: the original and a version of it that somebody already mosaicked.

Where the two differ is where a person decided to cover something. Comparing them frame by frame gives regions (boxes in the
original's full-resolution pixels) without anybody clicking - material for training a detector, including for things no
model here detects (bodily fluids). Nothing leaves the machine; the result holds no file names or paths, only the original's
fingerprint.

What this can and cannot tell:
  * a region says "this was covered", not what it was (face, genitalia, fluid ...): one class, "censor"
  * everything else that differs is found too: a logo, subtitles, a colour grade, a crop. A change in the same place on
    almost every frame is reported as a "static place" (it may be an overlay, or a subject that does not move) and is only
    left out on request; a frame that differs almost everywhere is skipped
  * both videos are lossy: small differences are compression noise, so only clearly changed, reasonably large areas count
  * the two must show the same frames at the same frame rate. They need not have the same length: the start and the end of
    both are matched on small grey signatures, which gives the frame offset at the start and at the end. Equal offsets: one
    stretch. Different offsets: something was cut out (or put in) in the middle; one such cut is located and the two
    stretches are compared separately. More than one cut, speed changes or a different frame rate are not handled - the
    report says how well each stretch matches
  * the copy may show the picture slightly zoomed, shifted or turned (an editor's "scale to fill", a stabiliser) and with
    other colours (a grade). Both are measured on a few frames and undone before comparing; without that every edge in the
    picture would count as changed. A zoom that changes during the video is not handled (the report shows the spread)
  * only every N-th frame is compared (neighbouring frames are near duplicates and training takes every 15th anyway); the
    videos still have to be decoded in full, which is what takes the time on 4K footage
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .video_io import CREATE_NO_WINDOW, VideoInfo, find_tool, probe_video

VERSION = 1
Box = Tuple[int, int, int, int]
SIG = (32, 18)                # size of the grey signature frames used for matching


def _seek_time(info: VideoInfo, idx: int) -> float:
    """-ss value whose first decoded frame is frame idx (constant frame rate assumed; ffmpeg adds the file's start time)."""
    file_start = min(info.video_start_time, info.audio_start_time) if info.has_audio else info.video_start_time
    return max(0.0, info.video_start_time - file_start + (idx - 0.5) / info.fps)


class _Frames:
    """Frames start, start+step, ... of a video as arrays of the given size (BGR, or grey). All frames in between are decoded
    (there is no way around that) but only the wanted ones are scaled and piped."""

    def __init__(self, info: VideoInfo, start: int, count: Optional[int], size: Tuple[int, int], step: int = 1, grey: bool = False,
                 hwaccel: bool = True):
        self.shape = (size[1], size[0]) if grey else (size[1], size[0], 3)
        cmd = [find_tool("ffmpeg"), "-v", "error", "-nostdin"]
        if hwaccel:
            cmd += ["-hwaccel", "auto"]                          # falls back to the CPU by itself when the format is not supported
        if start > 0:
            cmd += ["-ss", f"{_seek_time(info, start):.6f}"]
        cmd += ["-i", info.path, "-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough"]
        if count is not None:
            cmd += ["-frames:v", str(count)]
        vf = ([f"select=not(mod(n\\,{step}))"] if step > 1 else []) + [f"scale={size[0]}:{size[1]}:flags=area"]
        cmd += ["-vf", ",".join(vf), "-pix_fmt", "gray" if grey else "bgr24", "-f", "rawvideo", "-"]
        self._p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, creationflags=CREATE_NO_WINDOW)

    def read(self) -> Optional[np.ndarray]:
        arr = np.empty(self.shape, np.uint8)
        mv = memoryview(arr).cast("B")
        got = 0
        while got < len(mv):
            k = self._p.stdout.readinto(mv[got:])
            if not k:
                return None
            got += k
        return arr

    def close(self):
        try:
            self._p.stdout.close()
            self._p.kill()
            self._p.wait(timeout=5)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def signatures(info: VideoInfo, start: int, count: Optional[int], hwaccel: bool = True) -> np.ndarray:
    """One small grey picture per frame (rows), brightness removed: enough to tell which frame of one video is which frame of
    the other, and cheap to compare at thousands of offsets."""
    rows = []
    with _Frames(info, max(0, start), count, SIG, grey=True, hwaccel=hwaccel) as r:
        while count is None or len(rows) < count:
            f = r.read()
            if f is None:
                break
            v = f.reshape(-1).astype(np.float32)
            rows.append(v - v.mean())
    return np.asarray(rows, np.float32).reshape(len(rows), SIG[0] * SIG[1])


def _cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per frame: the mean difference between two signature rows. A mosaic hardly shows at this size (it keeps the average of
    what it covers); a subject that moved does, also in front of a fixed camera where most of the picture stays the same."""
    return np.abs(a - b).mean(axis=1)


def best_shift(a: np.ndarray, b: np.ndarray, min_overlap: int) -> Tuple[int, float, float]:
    """Shift s so that b[i + s] shows the same frame as a[i]. Returns (s, cost at s, cost of the best clearly different shift):
    the further apart the two costs, the surer the match. A still scene matches at every shift - then the two are equal."""
    costs: Dict[int, float] = {}
    for s in range(-(len(a) - min_overlap), len(b) - min_overlap + 1):
        lo, hi = max(0, -s), min(len(a), len(b) - s)
        if hi - lo < min_overlap:
            continue
        idx = np.unique(np.linspace(lo, hi - 1, min(hi - lo, 200)).astype(int))
        costs[s] = float(_cost(a[idx], b[idx + s]).mean())
    if not costs:
        raise ValueError("the videos are too short to be matched")
    best = min(costs, key=lambda s: (costs[s], abs(s)))
    others = [v for s, v in costs.items() if abs(s - best) > 10]      # a slow scene fits almost as well a few frames off
    return best, costs[best], (min(others) if others else float("inf"))


def _cost_series(so: np.ndarray, c: VideoInfo, a: int, k: int, hwaccel: bool) -> np.ndarray:
    """Cost of original frames a .. a+len(so) against the censored frames k further on (inf where there is no such frame)."""
    out = np.full(len(so), np.inf, np.float32)
    lo, hi = max(0, -(a + k)), min(len(so), c.nb_frames - (a + k))
    if hi > lo:
        sc = signatures(c, a + k + lo, hi - lo, hwaccel)
        out[lo:lo + len(sc)] = _cost(so[lo:lo + len(sc)], sc)
    return out


def align(o: VideoInfo, c: VideoInfo, hwaccel: bool = True, window: Optional[int] = None) -> dict:
    """Which frames of the censored video show which frames of the original. Returns {"segments": [(first original frame,
    number of original frames, offset)], ...}: censored frame i + offset shows original frame i inside a segment."""
    n_o, n_c = o.nb_frames, c.nb_frames
    w = window or int(min(max(abs(n_o - n_c) + 900, 1200), 6000))
    w_o, w_c = min(w, n_o), min(w, n_c)
    m = max(4, min(150, min(w_o, w_c) // 3))
    k_head, cost_h, other_h = best_shift(signatures(o, 0, w_o, hwaccel), signatures(c, 0, w_c, hwaccel), m)
    info = {"head_offset": k_head, "head_cost": round(cost_h, 3), "head_runner_up": round(min(other_h, 999.0), 3), "cut": False}
    k_end = k_head
    if w_o < n_o or w_c < n_c:                                   # the windows did not cover the whole videos: look at the ends too
        t_o, t_c = n_o - w_o, n_c - w_c
        so, sc = signatures(o, t_o, None, hwaccel), signatures(c, t_c, None, hwaccel)
        n_o, n_c = t_o + len(so), t_c + len(sc)                  # the real frame counts
        s, cost_t, other_t = best_shift(so, sc, m)
        k_end = s + t_c - t_o
        info.update(tail_offset=k_end, tail_cost=round(cost_t, 3), tail_runner_up=round(min(other_t, 999.0), 3))
    sure = lambda best, other: other - best > max(0.3, 0.1 * best)   # noqa: E731  (a still scene fits at any offset)
    info["confident"] = bool(sure(cost_h, other_h) and sure(info.get("tail_cost", 0.0), info.get("tail_runner_up", 999.0)))

    def stretch(first: int, k: int, end: int) -> Tuple[int, int, int]:
        first = max(first, 0, -k)
        return first, max(0, min(end, n_o, n_c - k) - first), k

    if k_end == k_head:
        info["segments"] = [stretch(0, k_head, n_o)]
        return info
    # Different offsets at the two ends: frames were cut out of (or put into) the middle. Find where by halving: at a place,
    # which of the two offsets fits better? Then look at every frame around that place.
    info["cut"] = True
    c2 = VideoInfo(**{**c.__dict__, "nb_frames": n_c})
    lo, hi = max(0, -k_head), max(0, n_o - m)
    while hi - lo > 64:
        mid = (lo + hi) // 2
        so = signatures(o, mid, 16, hwaccel)
        if float(_cost_series(so, c2, mid, k_head, hwaccel).mean()) <= float(_cost_series(so, c2, mid, k_end, hwaccel).mean()):
            lo = mid
        else:
            hi = mid
    r = abs(k_head - k_end)
    a = max(0, lo - r - 16)
    so = signatures(o, a, min(n_o, hi + r + 16) - a, hwaccel)
    ch, ce = _cost_series(so, c2, a, k_head, hwaccel), _cost_series(so, c2, a, k_end, hwaccel)
    # Frames cut out of the original (gap > 0): the first stretch ends at x, the second starts at x + gap. Frames put in
    # (gap = 0): the original runs on, only the offset changes at x. Take the x where both stretches fit best.
    gap = max(0, k_head - k_end)
    ch, ce = np.minimum(ch, 1e3), np.minimum(ce, 1e3)
    before = np.concatenate([[0.0], np.cumsum(ch)])              # before[x]: cost of frames < x at the head offset
    after = np.concatenate([np.cumsum(ce[::-1])[::-1], [0.0]])   # after[x]: cost of frames >= x at the tail offset
    xs = np.arange(0, len(so) - gap + 1)
    x = int(xs[np.argmin(before[xs] + after[xs + gap])]) if len(xs) else 0
    end1, start2 = a + x, a + x + gap
    info.update(cut_at=end1, cut_frames=k_head - k_end)
    info["segments"] = [stretch(0, k_head, end1), stretch(start2, k_end, n_o)]
    return info


def analysis_size(info: VideoInfo, width: int = 960) -> Tuple[int, int]:
    w = min(width, info.width)
    h = int(round(info.height * w / info.width / 2)) * 2
    return w, h


def diff_regions(a: np.ndarray, b: np.ndarray, threshold: int = 22, min_area_frac: float = 0.0004) -> Tuple[List[Box], float]:
    """Changed regions between two BGR frames of the same size. Returns (boxes, fraction of the frame that changed)."""
    d = cv2.absdiff(a, b).max(axis=2)
    d = cv2.GaussianBlur(d, (0, 0), 2.0)                        # compression noise is fine-grained; a mosaic changes whole blocks
    m = (d > threshold).astype(np.uint8)
    k = max(3, int(round(a.shape[1] / 160)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k)))
    changed = float(m.mean())
    boxes: List[Box] = []
    min_area = min_area_frac * m.size
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area:
            boxes.append((x, y, x + w, y + h))
    return boxes, changed


def estimate_geometry(o: VideoInfo, c: VideoInfo, segments, size: Tuple[int, int], hwaccel: bool = True, samples: int = 7) -> dict:
    """How the picture of the mosaicked copy sits in the original's picture: a zoom, a shift, a small turn. Measured from
    matching corner points on a few frames; the median is used. Returns {"matrix": 2x3 (copy -> original, in analysis pixels)
    or None when the pictures already coincide, "scale", "rotation", "shift", "samples", "scale_spread"}."""
    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    places = [(first + int(length * (j + 0.5) / per), k) for first, length, k in segments
              for per in [max(1, round(samples * length / max(1, sum(sg[1] for sg in segments))))] for j in range(per)]
    found = []
    for f, k in places:
        with _Frames(o, f, 1, size, hwaccel=hwaccel) as ro, _Frames(c, f + k, 1, size, hwaccel=hwaccel) as rc:
            a, b = ro.read(), rc.read()
        if a is None or b is None:
            continue
        ka, da = orb.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
        kb, db = orb.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
        if da is None or db is None or len(ka) < 50 or len(kb) < 50:
            continue
        m = bf.match(db, da)
        if len(m) < 50:
            continue
        src, dst = np.float32([kb[x.queryIdx].pt for x in m]), np.float32([ka[x.trainIdx].pt for x in m])
        mat, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if mat is None or int(inl.sum()) < max(40, 0.25 * len(m)):
            continue
        found.append((float(np.hypot(mat[0, 0], mat[1, 0])), float(np.arctan2(mat[1, 0], mat[0, 0])), float(mat[0, 2]), float(mat[1, 2])))
    out = {"matrix": None, "scale": 1.0, "rotation": 0.0, "shift": [0.0, 0.0], "samples": len(found), "scale_spread": 0.0}
    if len(found) < 2:
        return out
    arr = np.array(found)
    sc, rot, tx, ty = (float(v) for v in np.median(arr, axis=0))
    out.update(scale=round(sc, 5), rotation=round(float(np.degrees(rot)), 4), shift=[round(tx, 2), round(ty, 2)],
               scale_spread=round(float(arr[:, 0].max() - arr[:, 0].min()), 5))
    # corner of the picture moved by less than half an analysis pixel: the same picture
    moved = max(abs(sc - 1) * size[0] / 2 + abs(tx - (1 - sc) * size[0] / 2), abs(sc - 1) * size[1] / 2 + abs(ty - (1 - sc) * size[1] / 2),
                abs(rot) * size[0] / 2, abs(tx), abs(ty))
    if moved >= 0.5:
        out["matrix"] = [[sc * np.cos(rot), -sc * np.sin(rot), tx], [sc * np.sin(rot), sc * np.cos(rot), ty]]
    return out


def match_colours(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """b with its colours fitted to a (one 3x3 matrix and an offset for the frame, least squares). Pixels that do not fit - the
    covered places - are left out and the fit is repeated, so that a mosaic does not pull the colours of everything else."""
    x = b[::6, ::6].reshape(-1, 3).astype(np.float32)
    y = a[::6, ::6].reshape(-1, 3).astype(np.float32)
    xs = np.hstack([x, np.ones((len(x), 1), np.float32)])
    keep = np.ones(len(x), bool)
    m = None
    for _ in range(3):
        if keep.sum() < 100:
            break
        m, *_ = np.linalg.lstsq(xs[keep], y[keep], rcond=None)
        res = np.abs(xs @ m - y).max(axis=1)
        keep = res <= max(6.0, float(np.percentile(res, 70)))
    if m is None:
        return b
    return cv2.transform(b, np.ascontiguousarray(m.T, dtype=np.float32))      # saturates to 0..255


def compare(original: str, censored: str, width: int = 960, max_offset: Optional[int] = None, threshold: int = 22,
            max_frames: Optional[int] = None, progress: Optional[Callable[[int, int], None]] = None,
            offset: Optional[int] = None, drop_static: bool = False, every: int = 5, hwaccel: bool = True,
            geometry: bool = True) -> dict:
    """Compare the two videos and return the label document (see module text). `offset` fixes the frame offset, max_offset=0
    means "they line up, do not search"; otherwise the videos are matched first (see align). `every`: compare every N-th frame."""
    o, c = probe_video(original, with_timestamps=False), probe_video(censored, with_timestamps=False)
    notes = []
    if abs(o.fps - c.fps) > 0.01:
        raise ValueError(f"different frame rates ({o.fps:.3f} and {c.fps:.3f}): the frames cannot be matched one to one")
    if abs(o.width / o.height - c.width / c.height) > 0.01:
        raise ValueError(f"different picture shapes ({o.width}x{o.height} and {c.width}x{c.height}): one of them was cropped")
    if (o.width, o.height) != (c.width, c.height):
        notes.append(f"different sizes ({o.width}x{o.height} and {c.width}x{c.height}): compared at a common small size")
    size = analysis_size(o, width)
    step = max(1, int(every))
    if progress:
        progress(0, min(o.nb_frames, c.nb_frames) // step)
    if offset is not None or max_offset == 0:
        k = offset or 0
        first = max(0, -k)
        alignment = {"head_offset": k, "cut": False, "confident": True, "given": True,
                     "segments": [(first, max(0, min(o.nb_frames, c.nb_frames - k) - first), k)]}
    else:
        alignment = align(o, c, hwaccel, window=(max_offset + 900) if max_offset else None)
    segments = [list(sg) for sg in alignment.pop("segments") if sg[1] > 0]
    if max_frames:                                               # only the first max_frames frames of the original
        left = max_frames
        for sg in segments:
            sg[1] = min(sg[1], left)
            left -= sg[1]
        segments = [sg for sg in segments if sg[1] > 0]
    if not segments:
        raise ValueError("the two videos have no frames in common that could be matched")
    total = sum(-(-sg[1] // step) for sg in segments)
    kx, ky = o.width / size[0], o.height / size[1]
    geometry = estimate_geometry(o, c, segments, size, hwaccel) if geometry else {"matrix": None, "samples": 0, "off": True}
    warp, outside = None, None
    if geometry.get("matrix"):
        warp = np.float32(geometry["matrix"])
        seen = cv2.warpAffine(np.full((size[1], size[0]), 255, np.uint8), warp, size, flags=cv2.INTER_LINEAR)
        outside = cv2.dilate((seen < 250).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)   # the copy does not show this part
        if geometry["scale_spread"] > 0.004:
            notes.append("the zoom of the copy changes during the video: places may be off where it differs from the typical zoom")
    geometry = {k: v for k, v in geometry.items() if k != "matrix"}
    geometry["corrected"] = warp is not None
    colour_fits = 0
    frames: Dict[int, List[Box]] = {}
    changed_frac, skipped_global, noise = [], [], []
    heat = np.zeros((size[1] // 8, size[0] // 8), np.int32)
    done, seg_docs = 0, []
    for first, length, k in segments:
        want = -(-length // step)
        seg_noise, got = [], 0
        with _Frames(o, first, want, size, step, hwaccel=hwaccel) as ro, _Frames(c, first + k, want, size, step, hwaccel=hwaccel) as rc:
            for i in range(want):
                a, b = ro.read(), rc.read()
                if a is None or b is None:
                    notes.append(f"stopped at frame {first + i * step}: one of the videos ended early")
                    break
                got += 1
                f = first + i * step
                if warp is not None:
                    b = cv2.warpAffine(b, warp, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    b[outside] = a[outside]
                if float(np.median(cv2.absdiff(a[::6, ::6], b[::6, ::6]))) > 3.0:      # other colours (a grade): fit them first
                    b = match_colours(b, a)
                    colour_fits += 1
                boxes, changed = diff_regions(a, b, threshold)
                changed_frac.append(changed)
                if i % 6 == 0:
                    seg_noise.append(float(np.median(cv2.absdiff(a, b))))
                if changed > 0.45:                               # nearly everything differs: a grade, a fade, a wrong match
                    skipped_global.append(f)
                elif boxes:
                    frames[f] = boxes
                    for x1, y1, x2, y2 in boxes:
                        heat[y1 // 8:max(y1 // 8 + 1, y2 // 8), x1 // 8:max(x1 // 8 + 1, x2 // 8)] += 1
                if progress and (done + i) % 20 == 0:
                    progress(done + i, total)
        done += got
        noise += seg_noise
        seg_docs.append({"first": first, "frames": length, "offset": k, "compared": got,
                         "difference": round(float(np.median(seg_noise)), 2) if seg_noise else None})
    n = done
    offset = segments[0][2]
    match_cost = alignment.get("head_cost", -1.0)
    # A place that is changed on almost every frame may be an overlay (logo, subtitle band) - or a subject that does not move
    # in front of a fixed camera. The comparison cannot tell, so such places are only reported; they are removed from the
    # labels when the caller says so (drop_static) after looking at the report.
    static = (heat >= 0.9 * max(1, n)).astype(np.uint8)
    overlays: List[Box] = []
    if static.any():
        contours, _ = cv2.findContours(static, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlays = [(x * 8, y * 8, (x + w) * 8, (y + h) * 8) for x, y, w, h in (cv2.boundingRect(k) for k in contours)]

        def inside(bx):
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            return any(v[0] <= cx <= v[2] and v[1] <= cy <= v[3] and (bx[2] - bx[0]) * (bx[3] - bx[1]) <= 1.5 * (v[2] - v[0]) * (v[3] - v[1])
                       for v in overlays)
        if drop_static:
            frames = {f: [bx for bx in bs if not inside(bx)] for f, bs in frames.items()}
            frames = {f: bs for f, bs in frames.items() if bs}
    full = lambda bx: [round(bx[0] * kx), round(bx[1] * ky), round(bx[2] * kx), round(bx[3] * ky)]   # noqa: E731
    return {
        "version": VERSION, "fingerprint": o.fingerprint, "size": [o.width, o.height], "fps": o.fps_rational, "class": "censor",
        "offset": offset, "frames_compared": n, "first_frame": segments[0][0], "step": step, "segments": seg_docs,
        "alignment": alignment, "geometry": geometry,
        "frames": {str(f): [full(bx) for bx in bs] for f, bs in sorted(frames.items())},
        "stats": {"frames_with_regions": len(frames), "regions": sum(len(v) for v in frames.values()),
                  "frames_skipped_global_change": len(skipped_global), "frames_colour_fitted": colour_fits,
                  "static_places": [full(v) for v in overlays], "static_places_dropped": bool(drop_static and overlays),
                  "median_changed_fraction": float(np.median(changed_frac)) if changed_frac else 0.0,
                  "background_difference": float(np.median(noise)) if noise else 0.0,      # 0-255; high = poor match or a grade
                  "offset_match_cost": match_cost},
        "notes": notes,
    }


def save_labels(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    os.replace(tmp, path)


def load_labels(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("version") != VERSION:
        raise ValueError(f"unsupported label file version {doc.get('version')!r}")
    return doc


def _merge_near(boxes: List[Box], gap_x: float, gap_y: float) -> List[Box]:
    """Join boxes that overlap or lie within the gap of each other (repeated until nothing joins)."""
    out = [list(b) for b in boxes]
    joined = True
    while joined:
        joined = False
        for i in range(len(out)):
            for j in range(len(out) - 1, i, -1):
                a, b = out[i], out[j]
                if a[0] - gap_x <= b[2] and b[0] - gap_x <= a[2] and a[1] - gap_y <= b[3] and b[1] - gap_y <= a[3]:
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del out[j]
                    joined = True
    return [tuple(b) for b in out]


def _iou(a: Box, b: Box) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def clean_regions(doc: dict, min_area: float = 0.003, gap: float = 0.01, min_iou: float = 0.2,
                  max_area: float = 0.25) -> Tuple[Dict[str, List[Box]], dict]:
    """The regions of a label file without the fragments a frame comparison leaves behind.

    A mosaic somebody put on is one patch of some size that stays for a while; compression differences between the two files
    are small specks that come and go. So, per frame: pieces closer than `gap` (share of the frame's width) become one box;
    a box is kept when it covers at least `min_area` of the frame AND a kept-size box overlaps it (IoU >= min_iou) in the
    compared frame before or after. A frame with a box above `max_area` is left out as a whole (the two files differ over a
    large part of the picture there: not a mosaic, and nothing in that frame can be trusted).
    Returns (frames, counts); the label file itself is not changed."""
    W, H = doc["size"]
    step = max(1, doc.get("step", 1))
    merged = {}
    n_in = 0
    for k, boxes in doc["frames"].items():
        n_in += len(boxes)
        m = _merge_near([tuple(b) for b in boxes], gap * W, gap * W)
        merged[int(k)] = [b for b in m if (b[2] - b[0]) * (b[3] - b[1]) >= min_area * W * H]
    frames = {}
    n_big = n_out = n_huge = 0
    for f, boxes in merged.items():
        n_big += len(boxes)
        if any((b[2] - b[0]) * (b[3] - b[1]) > max_area * W * H for b in boxes):
            n_huge += 1
            continue
        near = merged.get(f - step, []) + merged.get(f + step, [])
        keep = [list(b) for b in boxes if any(_iou(b, o) >= min_iou for o in near)]
        if keep:
            frames[str(f)] = keep
            n_out += len(keep)
    return frames, {"min_area": min_area, "gap": gap, "min_iou": min_iou, "max_area": max_area,
                    "frames_dropped_too_large": n_huge, "regions_in": n_in, "regions_after_size": n_big,
                    "regions_out": n_out, "frames_in": len(doc["frames"]), "frames_out": len(frames)}
