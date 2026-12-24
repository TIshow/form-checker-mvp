#!/usr/bin/env python3
r"""レッスンの記録と、前回との比較レポート（issue 021 段階 4）。

## ストローク（ラリーの動画から）

    # 1. ラリーから本人の打球を切り出す。一覧（sheet.jpg）を見て、違うものの番号を控える
    python tools/find_strokes.py rally.MOV --view side --hand right --out clips/0110

    # 2. 記録する。フォアとバックには自動で分かれる
    python tools/lesson.py add --student s01 --clips clips/0110 --drop 3,7 --focus shoulder_turn_deg

    # 3. レポートを作る。1回目はその日の数字、2回目からは前回との比較になる
    python tools/lesson.py report --student s01 --comment "肩をもう少し回す"
    # → http://127.0.0.1:8123/report.html?student=s01

## サーブとほかの競技（1本ずつ切った動画から）

    python tools/find_serves.py lesson.MOV --expect 10 --extract clips --sheet clips/sheet.png
    python tools/lesson.py add --student s01 --view side --fps 60 \
        --focus min_knee_deg_overall --videos clips/serve_*.mp4

    python tools/lesson.py add --student s02 --domain golf_swing --view face_on --fps 60 \
        --videos a.mp4 b.mp4 c.mp4 d.mp4 e.mp4

復元済みの関節列からでも記録できる（`--videos` の代わりに `--joints a/gv_joints.npy ...`）。
撮る向きの名前と、比べる指標は競技ごとに違う（`domains/<競技>.py`。一覧は `add --help`）。

## 決まり

- **1回に5本以上。** それより少ないと「変わったか」を判定できない
- **同じ打ち方・同じ向き・同じ手法**どうしだけを比べる。1日に何種類記録してもよい
- `--focus` は今日のテーマ。**次回それだけを単独で判定する**ので、比べる前に決めておく
- 復元は、GVHMR と SAM 3D Body の両方で行い、良いほうを組み合わせる（`core/combine.py`）。
  片方だけでも動く（`--method gvhmr` か `--method sam3d`）。手法を変えたら、前の記録とは比べられない
- **スマホの1倍で撮る。** 2倍で撮ったときだけ `--lens 48` を付ける（`--clips` では find_strokes.py のほうに）
- **やり直すときは `--redo`。** `--drop` の番号を変えて、もう一度実行する。復元は済んでいるので数秒で終わる
- 記録は `lessons/<生徒>/<日付>/` に残る。**生徒の身体の記録なので git に入れない。**
  `--student` には本名ではなく記号を使い、名前との対応表は別に持つこと
- 動画は復元のためクラウド（Modal）に送られる。撮る前に本人の了解を取ること
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import domains  # noqa: E402
from domains.base import short  # noqa: E402
from pipeline.files import PAGES, write_json  # noqa: E402
from pipeline.reconstruction import CHOICES  # noqa: E402
from pipeline.records import LIMIT, add, add_clips, add_videos, views_of  # noqa: E402
from pipeline.report import build_reports  # noqa: E402
from pipeline.video import LENS_MM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add", help="1回ぶんを記録する")
    p.add_argument("--student", required=True)
    p.add_argument("--date", default=date.today().isoformat())
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--clips", type=Path, help="tools/find_strokes.py で切り出したフォルダ")
    g.add_argument("--videos", nargs="+", type=Path, help="1本に1回の動作だけが入った動画")
    g.add_argument("--joints", nargs="+", type=Path, help="復元済みの関節列")
    p.add_argument("--focus", help="今日のテーマにする指標")
    p.add_argument("--method", choices=CHOICES, default="both", help="復元の手法。既定は両方（組み合わせる）")
    p.add_argument("--drop", default="", help="--clips のうち、使わない番号（例: 3,7）")
    p.add_argument("--redo", action="store_true", help="その日の同じ打ち方・向きの記録を捨てて作り直す")
    p.add_argument("--limit", type=int, default=LIMIT, help=f"--clips から使う本数の上限。打ち方ごと（既定 {LIMIT}）")
    p.add_argument("--domain", default="tennis_serve", choices=domains.names(), help="競技（既定はサーブ）")
    p.add_argument("--view", help="撮る向き。" + " ／ ".join(f"{n}: {views_of(n)}" for n in domains.names()))
    p.add_argument("--fps", type=float, help="撮影フレームレート")
    p.add_argument("--lens", type=float, help=f"--videos を撮ったレンズ [mm]。スマホの1倍は {LENS_MM:g}（既定）、2倍は 48")
    p = sub.add_parser("report", help="直近の2回を比べる。1回目なら、その日の数字だけを出す")
    p.add_argument("--student", required=True)
    p.add_argument("--before")
    p.add_argument("--after")
    p.add_argument("--comment", default="", help="コーチのコメント（画面でも書ける）")
    args = ap.parse_args()

    if args.cmd == "add":
        if args.clips:
            if args.view or args.fps or args.lens:
                raise SystemExit("--clips では --view と --fps と --lens は要りません（切り出したときのものを使います）")
            drop = {int(n) for n in args.drop.replace("、", ",").split(",") if n.strip()}
            done = add_clips(args.student, args.date, args.clips, args.method, drop, args.limit, args.focus, redo=args.redo)
        else:
            if not args.view or not args.fps:
                raise SystemExit("--view（撮る向き）と --fps（撮影フレームレート）を付けてください")
            one = (args.student, args.date, args.view, args.fps)
            done = [add_videos(*one, args.videos, args.domain, args.method, args.focus, args.lens or LENS_MM, redo=args.redo)
                    if args.videos else add(*one, args.joints, args.domain, args.focus, redo=args.redo, lens=args.lens)]
        for ses in done:
            n, d = len(ses["swings"]), domains.get(ses["domain"])
            print(f"✅ {args.student} {args.date} {short(d.label)}: {n}本"
                  + (f"、テーマ {ses['focus']}" if ses["focus"] else "")
                  + (f"（あと{5 - n}本あると、次回「変わったか」を判定できます）" if n < 5 else ""))
            lost = getattr(d, "unreliable_by_method", {}).get(ses["method"], ())
            if lost:
                print(f"   {ses['method']} では測れないので出しません: {'、'.join(d.metric_labels[k][0] for k in lost)}")
        return

    reps = build_reports(args.student, args.before, args.after, args.comment)
    dest = PAGES / "lessons" / args.student / "report.json"
    write_json(dest, {"reports": reps}, indent=1)
    print(f"✅ {dest}")
    for rep in reps:
        print(f"■ {rep['domain_label']}（{rep['view']}から、{rep['after']['n']}本）")
        for why in rep["reasons"] + ([rep["note"]] if rep["note"] else []):
            print(f"   ⚠️ {why}")
        if not rep["coach"]:
            print(f"   AIレポートはまだありません。付けるには: python tools/coach.py --lesson {rep['folder']}")
        for r in rep["rows"]:
            if not rep["before"] and r["after_mean"] is not None:
                print(f"   {'★' if r['focus'] else ' '} {r['label']}: {r['after_mean']:.{r['digits']}f} {r['unit']}")
            elif r.get("diff") is not None:
                print(f"   {'★' if r['focus'] else ' '} {r['label']}: {r['before_mean']:.{r['digits']}f} → "
                      f"{r['after_mean']:.{r['digits']}f} {r['unit']}  [{r['verdict']}]")
    print(f"→ http://127.0.0.1:8123/report.html?student={args.student}")


if __name__ == "__main__":
    main()
