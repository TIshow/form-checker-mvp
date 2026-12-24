#!/usr/bin/env python3
"""1本の長い動画から、サーブを1本ずつ切り出す（issue #10 の前段）。やり方は `pipeline/serves.py`。

    python tools/find_serves.py ~/Downloads/my_serve.MOV --expect 40
    python tools/find_serves.py X.MOV --sheet /tmp/sheet.png   # 目視確認用の一覧

## 誤検出の癖（`--sheet` で必ず目視すること）

実測で40本中10本が誤検出だった。内訳がそのまま癖を示している:

    打ち終わって定位置に戻る動き   7本  ← 最も多い
    サーブしに位置へ歩いていく     2本
    ボールを拾いに行く             1本

**主因は「打った後に戻る動き」。** サーブの山から6秒以上あとに別の山ができるので、
最小間隔のフィルタを素通りする。間隔を広げても、本当のサーブ間隔（中央9.9秒）に
近すぎて分離できない。

動きの量だけを見ている以上、これは原理的に区別できない。サーブは腕が上へ伸びる
動作なので、領域の上部だけを見れば分けられる可能性はあるが未実装。

一覧画像を出して目で確かめ、要らない番号を `--drop` で外す前提で使う。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import serves  # noqa: E402
from pipeline.files import write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="長い動画からサーブ区間を見つける")
    ap.add_argument("video")
    ap.add_argument("--expect", type=int,
                    help="想定本数。近づくようにしきい値を自動調整する")
    ap.add_argument("--pct", type=float, default=85.0,
                    help="しきい値の分位（--expect 指定時は無視）")
    ap.add_argument("--sheet", help="目視確認用の一覧画像の出力先")
    ap.add_argument("--json", help="区間を JSON で保存")
    ap.add_argument("--cache", help="動きの信号の保存先（既定: 動画と同じ場所）")
    ap.add_argument("--rescan", action="store_true",
                    help="キャッシュを無視して動画を読み直す")
    ap.add_argument("--start-index", type=int, default=1,
                    help="通し番号の開始。撮影が複数本に分かれているとき用")
    ap.add_argument("--from-labels", metavar="CSV",
                    help="検出をやり直さず、編集済みの labels.csv から区間を読む")
    ap.add_argument("--extract", metavar="DIR",
                    help="各区間を個別の mp4 に書き出す（目視と in/out 付けに使う）")
    ap.add_argument("--drop", default="",
                    help="外す番号（1始まり、カンマ区切り）。"
                         "--sheet で目視して誤検出を落とす")
    args = ap.parse_args()

    path = os.path.expanduser(args.video)
    import imageio.v3 as iio
    fps = iio.immeta(path, plugin="FFMPEG")["fps"]

    if args.from_labels:
        segs = serves.read_labels(os.path.expanduser(args.from_labels), video=Path(path).name)
        print(f"{path}\n  {args.from_labels} から {len(segs)}本を読みました")
        _report(segs, args, path, fps, pct=None)
        return

    # 動画の全復号に数分かかる。しきい値や余白を変えて試したいだけのときに
    # 毎回やり直すのは無駄なので、動きの信号を横に置いておく。
    cache = Path(args.cache) if args.cache else \
        Path(path).with_suffix(".motion.npz")
    if cache.exists() and not args.rescan:
        z = np.load(cache)
        sig, step, roi = z["sig"], int(z["step"]), tuple(z["roi"])
        print(f"{path}\n  信号をキャッシュから読みました（{cache}）")
        print(f"  人物の領域: 行{roi[0]}-{roi[1]} 列{roi[2]}-{roi[3]}")
    else:
        print(f"{path}\n動きの地図を作っています…")
        roi = serves.find_roi(path)
        print(f"  人物の領域（{serves.DETECT_SIZE[1]}x{serves.DETECT_SIZE[0]}換算）: "
              f"行{roi[0]}-{roi[1]} 列{roi[2]}-{roi[3]}")
        print("動きを測っています…")
        sig, step = serves.motion(path, roi)
        np.savez(cache, sig=sig, step=step, roi=np.array(roi))
        print(f"  信号を保存しました（{cache}）")
    dt = step / fps

    if args.expect:
        best, bestd = None, 1e9
        # 下限を70にしていたら、本数が足りない動画で張り付いた。広く探す。
        for pct in np.arange(40, 97, 0.5):
            segs = serves.segments(sig, dt, pct)
            d = abs(len(segs) - args.expect)
            if d < bestd:
                best, bestd, bestpct = segs, d, pct
        segs, pct = best, bestpct
        print(f"  分位を自動選択: {pct:.1f}%点 → {len(segs)}本"
              f"（想定 {args.expect}本）")
    else:
        segs = serves.segments(sig, dt, args.pct)
        pct = args.pct

    if args.drop:
        bad = {int(x) for x in args.drop.replace(" ", "").split(",") if x}
        kept = [g for i, g in enumerate(segs, 1) if i not in bad]
        print(f"  除外: {sorted(bad)} → {len(segs)}本 から {len(kept)}本")
        segs = kept

    _report(segs, args, path, fps, pct)


def _report(segs, args, path, fps, pct) -> None:
    durs = np.array([e - s for s, e in segs])
    print(f"\n{len(segs)}本  長さ 中央{np.median(durs):.1f}秒 "
          f"[{durs.min():.1f}〜{durs.max():.1f}]  合計{durs.sum()/60:.1f}分\n")
    for i, (s, e) in enumerate(segs, args.start_index):
        print(f"  {i:2d}  {int(s)//60}:{s%60:05.2f} 〜 {int(e)//60}:{e%60:05.2f}"
              f"  ({e-s:.1f}秒)")

    if args.json:
        write_json(Path(args.json), {"video": path, "fps": fps, "pct": pct,
                                     "segments": [{"start": round(s, 2), "end": round(e, 2)} for s, e in segs]}, indent=1)
        print(f"\n✅ {args.json}")

    if args.extract:
        serves.extract(path, segs, args.extract, args.start_index)

    if args.sheet:
        print("一覧画像を作っています…")
        serves.contact_sheet(path, segs, args.sheet, start_index=args.start_index)
        print(f"✅ {args.sheet}  — 本当にサーブか目で確かめてください")


if __name__ == "__main__":
    main()
