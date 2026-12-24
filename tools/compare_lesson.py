#!/usr/bin/env python3
r"""レッスンで記録した打球を、お手本の1本と横に並べて見るページのデータを作る。

    # 1. お手本がスロー加工の動画なら、撮ったときの速さに戻す（違えば何もせずに止まる）
    python tools/unslow.py slow.mp4 output/alcaraz/forehand.mp4

    # 2. 並べる。お手本の復元がまだなら、ここで行う（数分）
    python tools/compare_lesson.py --lesson s01/2026-12-03/tennis_forehand-side --clips clips/1203_img2458 \
        --ref output/alcaraz/forehand.mp4 --ref-label アルカラス --ref-contact 1.30 --name forehand

    # 3. AIレポートを付ける（`tools/coach.py`）
    python tools/coach.py --compare forehand
    # → http://127.0.0.1:8123/compare.html?set=forehand

サーブを GVHMR の復元で比べるのは `tools/make_compare.py`。ページは同じ `web/compare.html`。

## お手本の数字の扱い

- お手本は1本だけ。その選手の平均でも、正解でもない
- スロー加工の動画は、撮ったときのフレームレートが分からない（推定している）。秒と速さは並べない
- お手本の映像は、自分で見るためのもの。生徒に渡すレポート（`web/report.html`）には入れない
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.side_by_side import build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lesson", required=True, help="記録の場所（lessons/ から下）。例: s01/2026-12-03/tennis_forehand-side")
    ap.add_argument("--clips", required=True, type=Path, help="tools/find_strokes.py で切り出したフォルダ")
    ap.add_argument("--ref", required=True, type=Path, help="お手本の動画。1本だけ入ったもの")
    ap.add_argument("--ref-contact", required=True, type=float, help="お手本の打点。動画の先頭からの秒")
    ap.add_argument("--ref-label", default="お手本")
    ap.add_argument("--ref-lens", type=float, help="お手本を撮ったレンズ [mm、35mm 判換算]。分からなければ付けない")
    ap.add_argument("--label", default="生徒", help="左に出る名前")
    ap.add_argument("--name", required=True, help="URL の ?set= に入れる名前")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        ap.error("--name は半角英数字と - _ だけにしてください")
    res = build(args.lesson, args.clips, args.ref, args.ref_contact, args.ref_label, args.label, args.name,
                ref_lens=args.ref_lens)
    print(f"✅ web/data/compare/{args.name}/  {res['title']} {len(res['mine']['clips'])}本 と {args.ref_label}")
    for r in res["rows"]:
        show = lambda v: "—" if v is None else f"{v:.{r['digits']}f}"
        print(f"   {r['label']}: {' '.join(map(show, r['mine']))} ／ {args.ref_label} {show(r['ref'])} {r['unit']}")
    print(f"→ http://127.0.0.1:8123/compare.html?set={args.name}")


if __name__ == "__main__":
    main()
