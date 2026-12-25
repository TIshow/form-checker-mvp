#!/usr/bin/env python3
r"""お手本の動画を、並べる前に直す。スローを撮ったときの速さに戻し、カメラの動きを止める。

    # 同じ絵を何枚ずつか並べたスロー（自動で見分けて、1枚ずつに戻す）
    python tools/reference.py slow.mp4 output/alcaraz/forehand.mp4 --contact 5.2

    # 高速撮影のスロー。撮ったときの1秒あたりの枚数を渡す
    python tools/reference.py serve.mp4 output/zverev/serve.mp4 --shot 120 --start 2.87 --end 10.34 --contact 9.54

終わりに、`tools/compare_lesson.py` へ渡す値を出す。止まったカメラで撮った普通の速さの動画なら、直さなくてよい。

撮ったときの枚数は、動画からは分からない。投げ上げた球や弾んだ球が落ちるところで確かめられる（README「お手本を用意する」）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.reference import ready  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shot", type=float, help="撮ったときの、1秒あたりの枚数。付けなければ、動画ファイルのもの")
    ap.add_argument("--start", type=float, default=0.0, help="使うところの始め [秒]")
    ap.add_argument("--end", type=float, help="使うところの終わり [秒]。付けなければ最後まで")
    ap.add_argument("--contact", type=float, help="打点（投球なら、リリース） [秒]。そのコマを必ず残し、直した動画での時刻を出す")
    ap.add_argument("--lens", type=float, help="撮ったレンズ [mm、35mm 判換算]。付けなければ、カメラが動いたときの絵の歪みから見積もる")
    args = ap.parse_args()
    if not args.video.is_file():
        ap.error(f"動画がありません: {args.video}")

    r = ready(args.video, args.out, args.shot, args.start, args.end, args.contact, args.lens)
    print(f"✅ {args.out}  {r['frames']}枚、1秒に{r['fps']:.4g}枚、{r['frames'] / r['fps']:.2f}秒")
    print(f"   速さ: {'1/%.3g のスローを、元の速さに戻しました' % r['slow'] if r['slow'] > 1.05 else '変えていません'}")
    print(f"   カメラ: {'動きを止めました（背景に残ったずれは %.1fpx）' % r['left'] if r['still'] else '止まっていました'}")
    if r["guess"]:
        print(f"   レンズ: 35mm 判で {r['guess']:.0f}mm ほどと見積もりました")
    give = [f"{k} {v:.{digits}f}" for k, v, digits in (("--ref-contact", r["contact"], 3), ("--ref-lens", r["lens"], 0)) if v is not None]
    if give:
        print(f"→ tools/compare_lesson.py に渡す値: {' '.join(give)}")


if __name__ == "__main__":
    main()
