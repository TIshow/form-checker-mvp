#!/usr/bin/env python3
"""測った数字と根拠表から、生成AIに助言を書かせて保存する。

## レッスン（AIレポート。練習メニューまで出す）

    # お手本と並べたページ（compare.html）と、生徒に渡すレポート（report.html）の両方に付ける
    python tools/coach.py --compare forehand --about "初級者"

    # お手本が無いとき。レポートだけに付ける
    python tools/coach.py --lesson s01/2026-12-03/tennis_forehand-side

    # レポートに出すには、このあとでもう一度作る
    python tools/lesson.py report --student s01

## 1本の解析（ゴルフ・オペラ。clip.html の「改善点」）

    python tools/coach.py --clip golf_gvhmr            # → web/data/golf_gvhmr/coach.json

## 決まり

- `--dry-run` は、送る文章を見せるだけ。生成AIは呼ばない
- `--answer 答え.json` は、別のところで書いた答え（形は `--dry-run` の最後に出る）を、同じ検査にかけてから載せる。
  書いたモデルの名前を `--model` に入れる
- 送るのは数字と根拠表だけ。映像・名前・日付は送らない。`--about` にも名前を書かないこと
- レッスンの既定は Claude Opus 5.6。**送った内容は Anthropic に30日間保管される**（このモデルの条件）
- 生成AIを呼ぶには `uv pip install -e ".[coach]"` と、API へのサインインが要る（README）

根拠表は `domains/<競技>_evidence.py`。
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import coach, lesson_coach, progress  # noqa: E402
from tools import lesson  # noqa: E402

WEB = ROOT / "web" / "data"


def load_evidence(domain: str) -> tuple[list[dict], dict]:
    """根拠表と、出典の一覧。まだ無い競技なら空。"""
    try:
        mod = importlib.import_module(f"domains.{domain}_evidence")
    except ModuleNotFoundError:
        print(f"⚠️ {domain} の根拠表がまだ無いので、研究の裏づけは付きません")
        return [], {}
    return list(mod.EVIDENCE), getattr(mod, "PAPERS", {})


def read_json(path: Path, how: str) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise SystemExit(f"{path} がありません。{how}") from None


def lesson_material(folder: str, name: str | None, about: str) -> tuple[lesson_coach.Material, list[Path]]:
    """(材料, 書き込む場所)。name は、お手本と並べたデータの名前（web/data/compare/<name>）。"""
    pair = read_json(WEB / "compare" / name / "set.json", "先に tools/compare_lesson.py で作ってください") if name else None
    folder = pair["lesson"] if pair else folder.strip("/")
    where = lesson.STORE / folder
    ses = read_json(where / "session.json", "先に tools/lesson.py add で記録してください")
    rows = pair["rows"] if pair else progress.table(ses)
    if pair and lesson_coach.stamp(rows, "mine") != lesson_coach.stamp(progress.table(ses), "mine"):
        raise SystemExit("記録の数字が、並べたデータより新しくなっています。tools/compare_lesson.py で作り直してください")
    past = lesson.previous(ses["student"], ses["date"], ses["domain"], ses["view"])
    evidence, papers = load_evidence(ses["domain"])
    m = lesson_coach.Material(ses, rows, evidence, papers, pair and pair["ref"]["label"],
                              progress.compare(past, ses) if past else None, about)
    return m, [where, *([WEB / "compare" / name] if name else [])]


def clip_input(name: str) -> coach.CoachInput:
    clip = read_json(WEB / name / "clip.json", "先に tools/make_clip.py で作ってください")
    note = (f"復元: {clip.get('source', '?')}, {clip['metrics'].get('n_frames')}フレーム @{clip['fps']}fps, "
            f"座標 {clip.get('coords', '?')}. " + (clip.get("note") or ""))
    metrics, extra = dict(clip["metrics"]), {}
    if clip.get("audio"):
        # 音声の要約も計測値として渡す（キーは audio_ を前置）
        for h in clip["audio"]["summary"]:
            metrics[f"audio_{h['key']}"] = h["value"]
            extra[f"audio_{h['key']}"] = (h["label"], h["unit"], h["digits"], h["note"])
        note += f" 音声: {clip['audio']['note']}"
    return coach.CoachInput(name, clip["domain"], metrics, load_evidence(clip["domain"])[0], note, extra)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--compare", metavar="NAME", help="お手本と並べたデータ（tools/compare_lesson.py の --name）")
    g.add_argument("--lesson", metavar="FOLDER", help="記録の場所（lessons/ から下）")
    g.add_argument("--clip", metavar="NAME", help="web/data/<NAME>/clip.json")
    ap.add_argument("--about", default="", help="コーチから伝えておくこと（例: 初級者。低い球が苦手）。名前は書かない")
    ap.add_argument("--model", help=f"既定は、レッスンが {lesson_coach.MODEL}、--clip が {coach.DEFAULT_MODEL}")
    ap.add_argument("--dry-run", action="store_true", help="送る文章を見せるだけ")
    ap.add_argument("--answer", type=Path, help="別のところで書いた答え。検査してから載せる")
    args = ap.parse_args()

    def show(system: str, prompt: str) -> None:
        print(system, "-" * 60, prompt, sep="\n")

    try:
        if args.clip:
            if args.answer or args.about:
                ap.error("--answer と --about は、レッスン（--compare か --lesson）で使います")
            inp = clip_input(args.clip)
            if args.dry_run:
                return show(coach.SYSTEM, coach.build_prompt(inp))
            out, places = coach.run(inp, model=args.model or coach.DEFAULT_MODEL), [WEB / args.clip]
            done = f"改善点 {len(out['improvements'])} / 観察 {len(out['observations'])} / 降格 {out['demoted']}"
        else:
            m, places = lesson_material(args.lesson, args.compare, args.about)
            if args.dry_run:
                show(lesson_coach.SYSTEM, lesson_coach.prompt(m))
                print("-" * 60, json.dumps(lesson_coach.schema(m), ensure_ascii=False, indent=1), sep="\n")
                return
            if args.answer:
                out = lesson_coach.finish(m, read_json(args.answer, ""), args.model or lesson_coach.MODEL, "session")
            else:
                out = lesson_coach.run(m, model=args.model or lesson_coach.MODEL)
            done = f"いちばん直したいところ「{out['main']['title']}」、練習 {len(out['practice'])}つ、出典 {len(out['sources'])}件"
    except ValueError as e:                             # 答えが途中で切れた、確かめに通らない、など
        raise SystemExit(f"❌ {e}") from None
    for d in places:
        (d / "coach.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
        print(f"✅ {d / 'coach.json'}")
    print(f"   {done}")
    if args.compare:
        print(f"→ http://127.0.0.1:8123/compare.html?set={args.compare}")
    if not args.clip:
        print(f"→ 生徒に渡すレポートにも出すには: python tools/lesson.py report --student {m.session['student']}")


if __name__ == "__main__":
    main()
