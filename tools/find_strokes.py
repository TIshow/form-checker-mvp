#!/usr/bin/env python3
"""長い動画から、1人の打球や投球を1本ずつ見つけて切り出す。

    python tools/find_strokes.py ~/Downloads/rally.MOV --view side --hand right --out clips/0110
    python tools/find_strokes.py ~/Downloads/bullpen.MOV --sport pitching --view side --hand right --out clips/0111

`clips/0110/` に、1本ずつの動画・一覧（sheet.jpg）・`strokes.json` ができる。一覧を目で見て、
違うものがあれば番号を控え、`tools/lesson.py add --clips clips/0110 --drop 3,7` で外す。スマッシュは
「サーブ」として出る。

## 撮り方

- 三脚で固定し、**撮りたい人を一番大きく、足まで**入れる。レンズは1倍（0.5倍の広角は使わない）。60fps がよい。
  30fps では、打点の前後で手が25cm動く
- **フォアとバックは、横か前から。** 後ろからでは打点の位置と肘を測れない（手が体の前に隠れる）
- **サーブは、横（胸が見える側）か後ろから。** 前からでは測れない
- テニスは、音を消さない（打球音で打点を決める）
- **投球は、横（胸が見える側）から。** 前足が着くところまで枠に入れる

## なぜ切り出すのか

3D復元は1枚に1秒ほどかかる。長い動画を丸ごと渡すと時間も費用も増えるうえ、
立っているだけの区間で崩れる（`pipeline/serves.py` の冒頭）。

見つけ方は `pipeline/strokes.py`。人の姿勢も Mac の中で調べるので、**この段階では動画を外に送らない。**
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from domains.sports import SPORTS, VIEWS  # noqa: E402
from pipeline.strokes import MIN_ARM, MIN_SOUND, cut  # noqa: E402
from pipeline.video import LENS_MM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--sport", choices=SPORTS, default="tennis", help="、".join(f"{k} は{s.label}" for k, s in SPORTS.items()) + "（既定は %(default)s）")
    ap.add_argument("--view", required=True, choices=VIEWS, help="カメラを置いた場所")
    ap.add_argument("--hand", required=True, choices=("right", "left"), help="利き手")
    ap.add_argument("--out", required=True, type=Path, help="切り出した動画と一覧の置き場所")
    ap.add_argument("--lens", type=float, default=LENS_MM,
                    help="撮ったレンズの焦点距離 [mm]。スマホの1倍は 24（既定）、2倍は 48。望遠か、分からなければ 0")
    ap.add_argument("--min-sound", type=float, default=MIN_SOUND, help="打球音の鋭さの下限。取りこぼすときに下げる")
    ap.add_argument("--min-arm", type=float, default=MIN_ARM, help="腕の速さの下限。ボレーも拾いたいときに下げる")
    args = ap.parse_args()

    sport = SPORTS[args.sport]
    found = cut(args.video.expanduser(), args.out, args.view, args.hand, args.lens or None, args.sport, args.min_sound, args.min_arm)["strokes"]
    keep = [c for c in found if c["clip"]]
    n = Counter(c["kind"] for c in keep)
    print("✅ " + "、".join(f"{sport.about(k).label if k else '種類は不明'} {v}{sport.unit}" for k, v in n.most_common()) + f" → {args.out}")
    if len(keep) < len(found):
        print(f"   ほかに{len(found) - len(keep)}{sport.unit}は、体が切れているなどの理由で切り出していません（一覧の赤い字）")
    if args.view == "behind" and args.sport == "tennis":
        print("   後ろからなので、フォアとバックの打点の位置と肘は測れません。測りたいときは横か前から撮ってください")
    print(f"   {args.out / 'sheet.jpg'} を見て、違うものの番号を控えてください")


if __name__ == "__main__":
    main()
