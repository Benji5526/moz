"""Labels from an original / already-mosaicked pair of videos."""
import subprocess

import numpy as np

from src.detection import Det
from src.pair_labels import align, best_shift, compare, diff_regions, load_labels, save_labels
from src.video_io import probe_video
from src.pipeline import Config, Pipeline


def test_diff_regions_finds_the_covered_block_and_ignores_noise():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    a = np.repeat(np.repeat(a[::8, ::8], 8, 0), 8, 1)                       # blocky picture
    b = np.clip(a.astype(int) + rng.integers(-4, 5, a.shape), 0, 255).astype(np.uint8)       # "compression noise"
    assert diff_regions(a, b)[0] == []
    b[100:180, 300:420] = 128                                               # a covered region
    boxes, changed = diff_regions(a, b)
    assert len(boxes) == 1 and 0.03 < changed < 0.08
    x1, y1, x2, y2 = boxes[0]
    assert abs(x1 - 300) <= 12 and abs(y1 - 100) <= 12 and abs(x2 - 420) <= 12 and abs(y2 - 180) <= 12


class OneBox:
    def detect(self, bgr):
        return [Det(100.0, 40.0, 180.0, 100.0, 0.9, "FAKE")]


def test_compare_recovers_the_regions_of_a_mosaicked_copy(video, tmp_path):
    cfg = Config(input=video, output=str(tmp_path / "cens.mp4"), points=None, work_dir=str(tmp_path / "work"), log_dir=str(tmp_path / "logs"),
                 chunk_size=40, analysis_width=320, preset="ultrafast", crf=18, block=32, mosaic_style="solid", det_expand=0.0,
                 det_pad_px=0.0, max_frames=80)
    assert Pipeline(cfg, None, OneBox()).run() == 0
    doc = compare(video, cfg.output, width=640, max_offset=0, every=1)
    assert doc["frames_compared"] == 80 and doc["offset"] == 0 and doc["class"] == "censor"
    assert doc["stats"]["frames_with_regions"] >= 76 and doc["stats"]["frames_skipped_global_change"] == 0
    x1, y1, x2, y2 = doc["frames"]["40"][0]                                 # the box is (200..360, 80..200) in full-resolution pixels
    assert abs(x1 - 200) <= 16 and abs(y1 - 80) <= 16 and abs(x2 - 360) <= 16 and abs(y2 - 200) <= 16
    assert len(doc["stats"]["static_places"]) == 1 and not doc["stats"]["static_places_dropped"]      # it never moves: reported, kept
    assert compare(video, cfg.output, width=640, max_offset=0, drop_static=True, every=1)["stats"]["frames_with_regions"] == 0
    p = str(tmp_path / "l" / "labels.json")
    save_labels(p, doc)
    text = open(p, encoding="utf-8").read()
    assert load_labels(p)["frames"] == doc["frames"] and "cens.mp4" not in text and "synthetic" not in text and str(tmp_path) not in text


def test_best_shift_finds_where_one_sequence_sits_in_the_other():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 20, (300, 64)).astype(np.float32)
    b = a[37:260] + rng.normal(0, 2, (223, 64)).astype(np.float32)          # b[i] shows a[i + 37]
    s, cost, other = best_shift(a, b, 50)
    assert s == -37 and cost < 3 and other > 5 * cost
    assert best_shift(b, a, 50)[0] == 37
    still = np.zeros((100, 64), np.float32)                                 # a still scene fits everywhere: no clear winner
    s, cost, other = best_shift(still, still, 30)
    assert s == 0 and other == cost


def _recut(src, dst, keep):
    """A re-encoded copy of src holding only the frames for which the ffmpeg expression `keep` is true."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", f"select={keep},setpts=N/FRAME_RATE/TB", "-an", "-c:v", "libx264",
                    "-crf", "14", "-g", "30", "-pix_fmt", "yuv420p", dst], check=True)


def test_a_copy_with_the_start_and_the_end_cut_off_is_matched(video_noaudio, tmp_path):
    cut = str(tmp_path / "trimmed.mp4")
    _recut(video_noaudio, cut, r"between(n\,23\,149)")                      # 127 of the 160 frames
    seen = []
    doc = compare(video_noaudio, cut, width=640, every=4, progress=lambda i, n: seen.append((i, n)))
    assert doc["offset"] == -23 and doc["first_frame"] == 23 and not doc["alignment"]["cut"]
    assert doc["segments"] == [{"first": 23, "frames": 127, "offset": -23, "compared": 32, "difference": doc["segments"][0]["difference"]}]
    assert doc["step"] == 4 and doc["frames_compared"] == 32 and doc["frames"] == {}       # the same pictures: nothing was covered
    assert doc["stats"]["background_difference"] <= 2 and doc["stats"]["frames_skipped_global_change"] == 0
    assert seen[0][0] == 0 and seen[-1][1] == 32


def test_a_copy_with_a_part_cut_out_of_the_middle_is_matched_as_two_stretches(video_noaudio, tmp_path):
    cut = str(tmp_path / "middle.mp4")
    _recut(video_noaudio, cut, r"lt(n\,70)+gte(n\,90)")                      # frames 70..89 are gone
    o, c = probe_video(video_noaudio, with_timestamps=False), probe_video(cut, with_timestamps=False)
    al = align(o, c, window=40)                                             # small windows, so that the ends are looked at separately
    assert al["cut"] and al["head_offset"] == 0 and al["tail_offset"] == -20 and al["cut_frames"] == 20
    (f1, n1, k1), (f2, n2, k2) = al["segments"]
    assert (f1, k1, k2) == (0, 0, -20) and abs(n1 - 70) <= 2 and abs(f2 - 90) <= 2 and f2 + n2 == 160
    put_in = align(c, o, window=40)                                         # the other way round: 20 frames were put in
    assert put_in["cut"] and put_in["cut_frames"] == -20 and [s[2] for s in put_in["segments"]] == [0, 20]
    assert abs(put_in["segments"][0][1] - 70) <= 2 and sum(s[1] for s in put_in["segments"]) == 140


def test_dataset_frames_come_from_the_compared_frames_only():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
    from make_dataset import compared_frames, pick_frames
    doc = {"step": 5, "frames_compared": 60, "first_frame": 10, "frames": {str(f): [[0, 0, 9, 9]] for f in range(10, 110, 5)},
           "segments": [{"first": 10, "frames": 200, "offset": -10, "compared": 40}, {"first": 500, "frames": 100, "offset": -30, "compared": 20}]}
    frames = compared_frames(doc)
    assert len(frames) == 60 and frames[0] == 10 and frames[39] == 205 and frames[40] == 500 and frames[-1] == 595
    pos, neg = pick_frames(doc, every=15, background=1.0)
    assert pos == list(range(10, 110, 15)) and neg and set(neg) <= set(frames) and min(neg) > 110
    old = {"frames_compared": 30, "first_frame": 2, "frames": {"4": [[0, 0, 9, 9]]}}      # label files from before: every frame
    assert compared_frames(old) == list(range(2, 32)) and pick_frames(old, 15, 1.0)[0] == [4]


def test_cleaning_keeps_the_patch_and_drops_the_specks():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
    from make_dataset import pick_frames
    from src.pair_labels import clean_regions
    patch = [[400, 300, 500, 400], [505, 300, 600, 400]]          # one mosaic the comparison found as two pieces, 5 px apart
    frames = {str(f): [list(b) for b in patch] for f in range(0, 50, 5)}
    frames["10"].append([1500, 900, 1530, 930])                   # a small speck
    frames["20"].append([1200, 100, 1400, 300])                   # big enough, but there for one compared frame only
    frames["30"].append([0, 0, 1600, 900])                        # most of the picture differs: the frame cannot be trusted
    frames["100"] = [[100, 100, 300, 300]]                        # alone in time
    doc = {"size": [1920, 1080], "step": 5, "frames_compared": 40, "first_frame": 0, "frames": frames}
    out, counts = clean_regions(doc)
    assert sorted(int(f) for f in out) == [0, 5, 10, 15, 20, 25, 35, 40, 45]
    assert all(v == [[400, 300, 600, 400]] for v in out.values())
    assert counts["regions_in"] == 24 and counts["regions_out"] == 9 and counts["frames_dropped_too_large"] == 1
    assert doc["frames"]["10"][-1] == [1500, 900, 1530, 930]      # the label file's own regions are left as they were
    pos, neg = pick_frames(doc, every=5, background=5.0, frames=out)
    assert pos == sorted(int(f) for f in out)
    assert not {30, 100} & set(neg) and not {95, 105} & set(neg)  # a frame whose regions were cleaned away is not background


def _write_video(path, frames, vf=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x360", "-r", "30", "-i", "-"]
    cmd += (["-vf", vf] if vf else []) + ["-an", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", path]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def test_a_zoomed_and_regraded_copy_is_put_back_in_place_before_comparing(tmp_path):
    rng = np.random.default_rng(5)
    cells = rng.integers(40, 220, (23, 40, 3), dtype=np.uint8)              # a picture with corners to hold on to
    base = np.repeat(np.repeat(cells, 16, 0), 16, 1)[:360, :640]
    orig, cens = [], []
    for t in range(45):
        f = base.copy()
        f[300:330, 20 + 4 * t:60 + 4 * t] = (0, 255, 255)                   # something moves, so every frame differs
        orig.append(f)
        g = f.copy()
        g[80:200, 200:360] = 128                                            # the covered place
        cens.append(g)
    o, plain_copy, zoomed = (str(tmp_path / n) for n in ("orig.mp4", "cens.mp4", "zoomed.mp4"))
    _write_video(o, orig)
    _write_video(plain_copy, cens)
    _write_video(zoomed, cens, "scale=660:372,crop=640:360,eq=contrast=0.85:brightness=-0.04")     # 3 % larger, darker, flatter
    plain = compare(o, zoomed, width=640, max_offset=0, every=3, geometry=False)
    doc = compare(o, zoomed, width=640, max_offset=0, every=3)
    g = doc["geometry"]
    assert g["corrected"] and g["samples"] >= 5 and abs(g["scale"] - 640 / 660) < 0.004
    assert abs(g["shift"][0] - 9.7) < 1.5 and abs(g["shift"][1] - 5.5) < 1.5
    assert doc["stats"]["frames_colour_fitted"] == doc["frames_compared"] == 15
    assert doc["stats"]["median_changed_fraction"] < 0.12 < 0.3 < plain["stats"]["median_changed_fraction"]
    x1, y1, x2, y2 = max(doc["frames"]["21"], key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))          # the covered box, where it is in the original
    assert abs(x1 - 200) <= 16 and abs(y1 - 80) <= 16 and abs(x2 - 360) <= 16 and abs(y2 - 200) <= 16
    same = compare(o, plain_copy, width=640, max_offset=0, every=3)         # not zoomed, same colours: left alone
    assert not same["geometry"]["corrected"] and same["stats"]["frames_colour_fitted"] == 0
    assert len(same["frames"]["21"]) == 1
