#!/usr/bin/env python3
"""測った数字と根拠表から、生成AIにAIレポート（直すところと練習メニュー）を書かせて保存する。

    # 並べて見るページ（compare.html）と、生徒に渡すレポート（report.html）の両方に付ける。名前は、ページの ?set= の後ろ
    python tools/coach.py --compare forehand --about "初級者"

    # 並べたページを作っていないとき。レポートだけに付ける
    python tools/coach.py --lesson s01/2026-12-03/tennis_forehand-side

    # レポートに出すには、このあとでもう一度作る
    python tools/lesson.py report --student s01

## 決まり

- `--dry-run` は、送る文章を見せるだけ。生成AIは呼ばない
- `--answer 答え.json` は、別のところで書いた答え（形は `--dry-run` の最後に出る）を、同じ検査にかけてから載せる。
  書いたモデルの名前を `--model` に入れる
- 送るのは数字と根拠表だけ。映像・名前・日付は送らない。`--about` にも名前を書かないこと
- 既定は Claude Opus 5.6。**送った内容は Anthropic に30日間保管される**（このモデルの条件）
- 生成AIを呼ぶには `uv pip install -e ".[coach]"` と、API へのサインインが要る（README）

根拠表は `domains/<競技>_evidence.py`。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import lesson_coach  # noqa: E402
from pipeline.files import write_json  # noqa: E402
from pipeline.report import lesson_material, read_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--compare", metavar="NAME", help="並べて見るページの名前（?set= の後ろ）")
    g.add_argument("--lesson", metavar="FOLDER", help="記録の場所（lessons/ から下）")
    ap.add_argument("--about", default="", help="コーチから伝えておくこと（例: 初級者。低い球が苦手）。名前は書かない")
    ap.add_argument("--model", default=lesson_coach.MODEL, help="既定は %(default)s")
    ap.add_argument("--dry-run", action="store_true", help="送る文章を見せるだけ")
    ap.add_argument("--answer", type=Path, help="別のところで書いた答え。検査してから載せる")
    args = ap.parse_args()

    try:
        m, places = lesson_material(args.lesson, args.compare, args.about)
        if not m.evidence:
            print(f"⚠️ {m.session['domain']} の根拠表がまだ無いので、研究の裏づけは付きません")
        if args.dry_run:
            print(lesson_coach.SYSTEM, "-" * 60, lesson_coach.prompt(m), "-" * 60,
                  json.dumps(lesson_coach.schema(m), ensure_ascii=False, indent=1), sep="\n")
            return
        if args.answer:
            out = lesson_coach.finish(m, read_json(args.answer, ""), args.model, "session")
        else:
            out = lesson_coach.run(m, model=args.model)
    except ValueError as e:                             # 答えが途中で切れた、確かめに通らない、など
        raise SystemExit(f"❌ {e}") from None
    for d in places:
        write_json(d / "coach.json", out, indent=2)
        print(f"✅ {d / 'coach.json'}")
    print(f"   いちばん直したいところ「{out['main']['title']}」、練習 {len(out['practice'])}つ、出典 {len(out['sources'])}件")
    if args.compare:
        print(f"→ http://127.0.0.1:8123/compare.html?set={args.compare}")
    print(f"→ 生徒に渡すレポートにも出すには: python tools/lesson.py report --student {m.session['student']}")


if __name__ == "__main__":
    main()
