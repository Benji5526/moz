"""Make training labels from an original video and an already mosaicked version of it (see src/pair_labels.py).

    python tools/pair_labels.py ORIGINAL CENSORED [-o labels.json]

Writes logs/pair_labels/<fingerprint of the original>.json by default (no file names inside) and prints a summary: how well
the frames match, how many frames have regions, what was left out. Read the summary before trusting the labels."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.pair_labels import compare, save_labels  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("censored")
    ap.add_argument("-o", "--output")
    ap.add_argument("--width", type=int, default=960, help="width the frames are compared at")
    ap.add_argument("--max-offset", type=int, help="0 = the videos line up, do not search. Default: matched automatically, also "
                                                   "when the lengths differ or a part was cut out of the middle")
    ap.add_argument("--every", type=int, default=5, help="compare every N-th frame (1 = all; slower, no better for training)")
    ap.add_argument("--no-geometry", action="store_true", help="do not look for a zoom / shift of the copy's picture")
    ap.add_argument("--no-hwaccel", action="store_true", help="decode on the CPU only")
    ap.add_argument("--offset", type=int, help="use this frame offset instead of searching")
    ap.add_argument("--threshold", type=int, default=22, help="pixel difference (0-255) that counts as changed")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--summary-out", help="also write the printed summary to this JSON file")
    ap.add_argument("--progress-json", action="store_true", help="print '@@STEP {json}' progress lines (for the desktop app)")
    ap.add_argument("--drop-static", action="store_true",
                    help="leave out places that are changed on almost every frame (logo, subtitle band). Only after checking the "
                         "'static_places' of a first run: a subject that does not move looks the same")
    a = ap.parse_args(argv)
    doc = compare(a.original, a.censored, a.width, a.max_offset, a.threshold, a.max_frames, offset=a.offset, drop_static=a.drop_static, every=a.every, hwaccel=not a.no_hwaccel, geometry=not a.no_geometry,
                  progress=(lambda i, n: print("@@STEP " + json.dumps({"done": i, "total": n}), flush=True)) if a.progress_json
                  else (lambda i, n: print(f"\r{i}/{n}", end="", file=sys.stderr)))
    print(file=sys.stderr)
    out = a.output or os.path.join(ROOT, "logs", "pair_labels", doc["fingerprint"] + ".json")
    save_labels(out, doc)
    summary = {"labels": out, "fingerprint": doc["fingerprint"], "offset": doc["offset"], "frames_compared": doc["frames_compared"],
               "step": doc["step"], "segments": doc["segments"], "alignment": doc["alignment"], "geometry": doc["geometry"],
               **doc["stats"], "notes": doc["notes"]}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    if a.summary_out:
        with open(a.summary_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
