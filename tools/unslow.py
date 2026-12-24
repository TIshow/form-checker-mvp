#!/usr/bin/env python3
"""同じ絵を何枚ずつか並べて作ったスロー動画を、撮ったときの速さの動画に戻す。

    python tools/unslow.py slow.mp4 output_x/forehand.mp4

ネット上のスロー動画には、普通の速さで撮った映像の1枚を4枚ずつ並べただけのものがある。
そのまま復元すると、同じ姿勢を4回ずつ推定することになり、時間も4倍になる。それだけでなく、
止まっては跳ぶ動きになるので、平滑化と速さの計算が狂う。先に1枚ずつに戻しておけば、
ここから後ろの道具（復元、`make_compare.py`）は、普通の動画として扱える。

高速度カメラで撮ったスロー動画は、どの絵も違うので、この道具の出番ではない（何もせずに止まる）。

撮ったときのフレームレートは、動画からは分からない。既定では「動画ファイルのフレームレートで撮り、
あとから並べて遅くした」とみなす。違うと分かっているときは --fps で渡す。
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

#: 絵の変わり目を探すときの縮小サイズ
SMALL = 160
#: 何枚ずつの繰り返しまで探すか
MOST = 16


def changes(video: Path) -> np.ndarray:
    """隣り合うコマの差（明るさの平均）。長さは コマ数−1。"""
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-vf", f"scale={SMALL}:{SMALL},format=gray",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    F = np.frombuffer(raw, np.uint8).reshape(-1, SMALL, SMALL).astype(np.int16)
    return np.abs(np.diff(F, axis=0)).mean(axis=(1, 2))


def repeats(d: np.ndarray) -> tuple[int, int]:
    """(同じ絵が何枚ずつ続くか, 最初に絵が変わる位置)。繰り返しが無ければ (1, 0)。

    変わり目の差のほとんどが、それ以外の差のほとんどより、はっきり大きいことを求める。
    圧縮の都合で、同じ絵でも少しは違う（実例では 0.8 まで。本当の変わり目は 5.3 以上）。
    """
    for k in range(2, min(MOST, len(d) // 4) + 1):
        for o in range(k):
            turn = np.zeros(len(d), bool)
            turn[o::k] = True
            if np.percentile(d[turn], 10) > 5 * max(np.percentile(d[~turn], 95), 0.05):
                return k, o
    return 1, 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fps", type=float, help="撮ったときのフレームレート（既定は、動画ファイルのもの）")
    args = ap.parse_args()

    d = changes(args.video)
    k, o = repeats(d)
    if k == 1:
        raise SystemExit("同じ絵の規則的な繰り返しはありません。この道具は要りません")
    n = len(d) + 1
    # 変わり目の直後は前の絵がにじむことがあるので、続いている間の真ん中を取る
    keep = [o // 2, *(i for i in range(o + 1 + k // 2, n, k))]
    fps = args.fps or next(imageio_ffmpeg.read_frames(str(args.video)))["fps"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pick = "+".join(f"eq(n\\,{i})" for i in keep)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(args.video), "-an",
                    "-vf", f"select='{pick}',setpts=N/{fps}/TB", "-r", str(fps), "-c:v", "libx264", "-crf", "14",
                    "-pix_fmt", "yuv420p", str(args.out)], check=True)
    print(f"✅ {args.out}: {n}枚のうち、違う絵は{len(keep)}枚（{k}枚ずつの繰り返し ＝ 1/{k}の速さのスロー）。"
          f"{fps:g}fps で {len(keep) / fps:.2f} 秒")


if __name__ == "__main__":
    main()
