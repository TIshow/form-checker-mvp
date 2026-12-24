#!/usr/bin/env python3
"""動画の実フレームレートを調べる。ffprobe も追加ライブラリも要らない。

    python tools/videoinfo.py videos/tennis/temp_my_serve.mp4

fps を取り違えると、時間に関わる指標（伸び上がり秒数・角速度・打点タイミング）が
すべて倍率ごとずれる。実際 60fps の動画を 30fps として解析し、2倍ずれていた。
解析前にここで確かめる。

注意: ここで出るのは**コンテナ上の再生フレームレート**。スローモーションとして
引き伸ばして保存された動画は、実際の撮影レートがこれより高い。その場合は
`--fps` に実撮影レートを手で指定すること（跳んでいる動きなら `tools/estimate_fps.py` で推定できる）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.video import video_info  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", metavar="動画")
    for path in ap.parse_args().videos:
        info = video_info(path)
        print(f"\n{path}")
        if not info:
            print("  映像トラックを読めませんでした")
            continue
        print(f"  解像度   : {info['width']}x{info['height']}")
        print(f"  フレーム数: {info['frames']}")
        print(f"  再生時間 : {info['seconds']:.2f} 秒")
        print(f"  fps      : {info['fps']:.2f}"
              + ("  ※可変フレームレート" if info["vfr"] else ""))
        print(f"  → 解析: python -m analysis --joints gv_joints.npy "
              f"--fps {info['fps']:.0f} --save output")


if __name__ == "__main__":
    main()
