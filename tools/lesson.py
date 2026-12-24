#!/usr/bin/env python3
"""レッスンの記録と、前回との比較レポート（issue 021 段階 4）。

    # 1回ぶんを記録する。動画は1スイング1本、1回に5本以上
    python tools/lesson.py add --student s01 --date 2026-12-24 --view face_on --fps 60 \
        --focus head_move_cm --videos a.mp4 b.mp4 c.mp4 d.mp4 e.mp4

    # 復元済みの関節列からでもよい
    python tools/lesson.py add --student s01 --date 2027-01-10 --view face_on --fps 60 \
        --joints out1/s3_joints.npy out2/s3_joints.npy ...

    # 直近の2回を比べる（--before / --after で日付も選べる）
    python tools/lesson.py report --student s01 --comment "テークバックを低く"
    # → http://127.0.0.1:8123/report.html?student=s01

ゴルフ以外は `--domain` を付ける。撮る向きの名前と、比べる指標は競技ごとに違う
（`domains/<競技>.py` が持つ。一覧は `add --help`）。

    python tools/lesson.py add --student me --domain tennis_serve --view side --fps 60 \
        --joints serve1/gv_joints.npy serve2/gv_joints.npy ...

記録は `lessons/<生徒>/<日付>/` に残る。**生徒の身体の記録なので git に入れない。**
`--student` には本名ではなく記号を使い、名前との対応表は別に持つこと。

動画からの復元は SAM 3D Body で行う（GVHMR は登録が済むまで人に見せる結果に使わない。
issue 009）。`--focus` は今日のテーマ。**次回それだけを単独で判定する**ので、
比べる前に決めておく。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis  # noqa: E402
import domains  # noqa: E402
from analysis import progress  # noqa: E402
from core.filter import temporal_smooth, window_for  # noqa: E402
from domains.base import short  # noqa: E402
from tools.make_compare import sanitize  # noqa: E402

STORE = ROOT / "lessons"
WEB = ROOT / "web" / "data" / "lessons"
METHODS = {"s3": "SAM 3D Body", "gv": "GVHMR"}
#: 1枚ずつ推定する手法は、スロー撮影だとぶれが動きを埋め尽くし、局面を取り違える
#: （実測: 打撃 240fps で接地とインパクトが 8ms 差に潰れた。core/filter.py）。
#: この fps 相当まで平滑化してから測る。60fps 以下の撮影では何も変わらない。
SMOOTH_TO_FPS = {"SAM 3D Body": 60.0}


def _safe(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
        raise SystemExit(f"--student は半角英数字と - _ だけにしてください: {name!r}")
    return name


def _dump(path: Path, obj) -> None:
    clean, _ = sanitize(obj)
    path.write_text(json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
                    encoding="utf-8")


def _views(domain: str) -> str:
    return "、".join(f"{k}={v}" for k, v in domains.get(domain).views.items())


def check(domain: str, view: str, focus: str | None) -> None:
    """撮り方とテーマの指定が、その競技で使えるか。**復元の前に**確かめる（1本に数分かかる）。"""
    d = domains.get(domain)
    if view not in d.views:
        raise SystemExit(f"--view は{short(d.label)}では次から選んでください: {_views(domain)}")
    keys = progress.progress_metrics(domain, view)
    if focus and focus not in keys:
        raise SystemExit(f"--focus はこの向きで測れる指標から選んでください: {', '.join(keys)}")


def reconstruct(video: Path, out: Path) -> Path:
    """動画1本を Modal で復元し、関節列のパスを返す。"""
    if not video.exists():
        raise SystemExit(f"動画がありません: {video}")
    modal = Path(sys.executable).with_name("modal")
    subprocess.run([str(modal), "run", str(ROOT / "backend/reconstruct_sam3d.py"),
                    "--video", str(video), "--out", str(out)], check=True, cwd=ROOT)
    return out / "s3_joints.npy"


def steady(joints: np.ndarray, fps: float, method: str) -> np.ndarray:
    """計測と表示に使う関節列。保存するのは生のほう。"""
    return temporal_smooth(joints, window_for(fps, SMOOTH_TO_FPS.get(method)))


def add(student: str, day: str, view: str, fps: float, joints: list[Path], domain: str,
        focus: str | None = None, store: Path = STORE) -> dict:
    """関節列を1回ぶんの記録として保存する。同じ日に足すと、続きとして加わる。"""
    check(domain, view, focus)
    prefixes = {Path(j).name.split("_")[0] for j in joints}
    if len(prefixes) != 1 or not prefixes <= set(METHODS):
        raise SystemExit("関節列は1つの手法に揃えてください（s3_joints.npy か gv_joints.npy）")
    d = Path(store) / _safe(student) / date.fromisoformat(day).isoformat()
    head = {"student": student, "date": day, "domain": domain, "view": view, "fps": fps,
            "method": METHODS[prefixes.pop()]}
    path = d / "session.json"
    ses = json.loads(path.read_text()) if path.exists() else {**head, "focus": None, "swings": []}
    clash = [k for k, v in head.items() if ses[k] != v]
    if clash:
        raise SystemExit(f"{path} と条件が違います: {', '.join(clash)}")
    if focus:
        ses["focus"] = focus
    d.mkdir(parents=True, exist_ok=True)
    for src in joints:
        J = np.load(src)
        m = analysis.analyze_json(steady(J, fps, head["method"]), fps, domain)["metrics"]
        name = f"swing_{len(ses['swings']) + 1:02d}.npy"
        np.save(d / name, J)
        ses["swings"].append({"file": name, "source": str(src), "metrics": m})
    _dump(path, ses)
    return ses


def load(student: str, day: str, store: Path = STORE) -> dict:
    return json.loads((Path(store) / _safe(student) / day / "session.json").read_text())


def build_report(student: str, before: str | None = None, after: str | None = None,
                 comment: str = "", store: Path = STORE, demo: bool = False) -> dict:
    base = Path(store) / _safe(student)
    days = sorted(p.parent.name for p in base.glob("*/session.json"))
    after = after or (days[-1] if days else None)
    before = before or next((x for x in reversed(days) if after and x < after), None)
    if not before or not after or before >= after:
        raise SystemExit(f"比べる2回がありません（記録: {', '.join(days) or 'なし'}）")
    a, b = load(student, before, store), load(student, after, store)
    res = progress.compare(a, b)
    d = domains.get(a["domain"])

    def side(ses: dict) -> dict:
        # 競技はその回のものを使う（違う競技どうしでも、断りのレポートは出す）
        i = progress.representative(ses, progress.progress_metrics(ses["domain"], ses["view"]))
        sw = ses["swings"][i]
        J = steady(np.load(base / ses["date"] / sw["file"]), ses["fps"], ses["method"])
        ph = {k: sw["metrics"]["phases"][k] for k in domains.get(ses["domain"]).report_phases}
        return {"date": ses["date"], "n": len(ses["swings"]), "swing": i + 1,
                "poses": progress.pose_images(J, ph)}

    return {"student": student, "domain_label": short(d.label), "view": short(d.views[a["view"]]),
            "method": b["method"], "fps": b["fps"], "comment": comment, "demo": demo,
            "phase_labels": d.phase_labels, "before": side(a), "after": side(b), **res}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add", help="1回ぶんを記録する")
    p.add_argument("--student", required=True)
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--view", required=True, help="撮る向き。" + " ／ ".join(
        f"{n}: {_views(n)}" for n in domains.names()))
    p.add_argument("--fps", type=float, required=True, help="撮影フレームレート")
    p.add_argument("--domain", default="golf_swing", choices=domains.names(), help="競技（既定はゴルフ）")
    p.add_argument("--focus", help="今日のテーマにする指標")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--videos", nargs="+", type=Path)
    g.add_argument("--joints", nargs="+", type=Path)
    p = sub.add_parser("report", help="2回を比べる")
    p.add_argument("--student", required=True)
    p.add_argument("--before")
    p.add_argument("--after")
    p.add_argument("--comment", default="", help="コーチのコメント（画面でも書ける）")
    args = ap.parse_args()

    if args.cmd == "add":
        check(args.domain, args.view, args.focus)
        joints = args.joints
        if args.videos:
            recon = STORE / _safe(args.student) / args.date / "recon"
            joints = [reconstruct(v, recon / v.stem) for v in args.videos]
        ses = add(args.student, args.date, args.view, args.fps, joints, args.domain, args.focus)
        n = len(ses["swings"])
        print(f"✅ {args.student} {args.date}: {n}本" + (f"、テーマ {ses['focus']}" if ses["focus"] else ""))
        if n < 5:
            print(f"   あと{5 - n}本あると、次回「変わったか」を判定できます")
        return

    rep = build_report(args.student, args.before, args.after, args.comment)
    dest = WEB / args.student / "report.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    _dump(dest, rep)
    print(f"✅ {dest}")
    for why in rep["reasons"]:
        print(f"   ⚠️ 比べられません: {why}")
    for r in rep["rows"]:
        if r["diff"] is not None:
            print(f"   {'★' if r['focus'] else ' '} {r['label']}: {r['before_mean']:.{r['digits']}f} → "
                  f"{r['after_mean']:.{r['digits']}f} {r['unit']}  [{r['verdict']}]")
    print(f"→ http://127.0.0.1:8123/report.html?student={args.student}")


if __name__ == "__main__":
    main()
