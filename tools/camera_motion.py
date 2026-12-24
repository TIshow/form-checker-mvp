#!/usr/bin/env python3
"""動画のカメラが動いているかを調べる（issue #8）。

    python tools/camera_motion.py ~/Downloads/zverev_serve.mp4
    python tools/camera_motion.py video.mp4 --start 7.3 --end 11.0

なぜ調べるのか、どう測るのかは `pipeline/camera.py`。

必要なもの: `pip install -e '.[video]'`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.camera import analyze, summarize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="カメラが動いているかを調べる")
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    args = ap.parse_args()

    r = analyze(args.video, args.start, args.end)
    print(f"\n{args.video}")
    print(f"  再生fps  : {r['fps']:.2f}   短辺 {r['short_side_px']}px   "
          f"{r['samples']}点を測定")
    print("\n  区間ごとのずれ")
    for s in r["steps"]:
        mark = "  ← 動いている" if s["mag"] > 0.004 * r["short_side_px"] else ""
        print(f"    {s['t']:6.2f}s  横{s['dx']:+5d}px 縦{s['dy']:+5d}px{mark}")
    print(f"\n  中央値: 毎秒 {r['median_px_per_sec']:.1f}px "
          f"（短辺の {r['motion_per_sec']*100:.2f}%）")
    if r["cuts"]:
        print(f"  カット切り替わりらしき時刻: "
              f"{', '.join(f'{t:.2f}s' for t in r['cuts'])}")
    print()
    if r["is_static"]:
        print("  ✅ 静止カメラとみなせます。`-s` での復元は妥当です。")
    else:
        for m in summarize(r):
            print(f"  ⚠️ {m}")
        print("\n  → 対処は docs/issues/008-moving-camera-slam.md")


if __name__ == "__main__":
    sys.exit(main())
