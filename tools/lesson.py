#!/usr/bin/env python3
"""レッスンの記録と、前回との比較レポート（issue 021 段階 4）。

    # 1. 長い動画からサーブを切り出す。一覧画像を見て、サーブでないものは --drop で外す
    python tools/find_serves.py lesson.MOV --expect 10 --extract clips --sheet clips/sheet.png

    # 2. 1回ぶんを記録する。動画は1本に1サーブ、1回に5本以上。同時に処理する
    python tools/lesson.py add --student s01 --view side --fps 60 --method gvhmr \
        --focus min_knee_deg_overall --videos clips/serve_*.mp4

    # 3. レポートを作る。1回目はその日の数字、2回目からは前回との比較になる
    #    （--before / --after で日付も選べる）
    python tools/lesson.py report --student s01 --comment "膝をもう少し深く"
    # → http://127.0.0.1:8123/report.html?student=s01

復元済みの関節列からでも記録できる（`--videos` の代わりに `--joints a/gv_joints.npy ...`）。
テニス以外は `--domain` を付ける。撮る向きの名前と、比べる指標は競技ごとに違う
（`domains/<競技>.py` が持つ。一覧は `add --help`）。

    python tools/lesson.py add --student s02 --domain golf_swing --view face_on --fps 60 \
        --method sam3d --videos a.mp4 b.mp4 c.mp4 d.mp4 e.mp4

`--method` は復元の手法。**毎回同じものを使う**（違う手法どうしは比べない）。

    gvhmr  サーブはこちら。個人利用は登録不要。商用や団体の活動で使うなら、始める前に登録が要る
    sam3d  商用を目指すもの（ゴルフ）。サーブの上下の動きは測れない（どちらも issue 021）

記録は `lessons/<生徒>/<日付>/` に残る。**生徒の身体の記録なので git に入れない。**
`--student` には本名ではなく記号を使い、名前との対応表は別に持つこと。
動画は復元のためクラウド（Modal）に送られる。撮る前に本人の了解を取ること。

`--focus` は今日のテーマ。**次回それだけを単独で判定する**ので、比べる前に決めておく。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
from tools.videoinfo import video_info  # noqa: E402

STORE = ROOT / "lessons"
WEB = ROOT / "web" / "data" / "lessons"
METHODS = {"s3": "SAM 3D Body", "gv": "GVHMR"}
#: --method -> (backend/ のモジュール, 出てくる関節列)
BACKENDS = {"gvhmr": ("reconstruct", "gv_joints.npy"),
            "sam3d": ("reconstruct_sam3d", "s3_joints.npy")}
#: 同時に復元する本数。Modal の無料プランで同時に使える GPU が10台
PARALLEL = 10
#: これより長い動画は、1本に何回も動作が入っているとみなして止める
MAX_SECONDS = 20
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


def check_videos(videos: list[Path], fps: float) -> list[str]:
    """復元の前に分かる間違いを止め、動画の中身から作った印を返す。"""
    marks: list[str] = []
    for v in videos:
        if not v.is_file():
            raise SystemExit(f"動画がありません: {v}")
        info = video_info(str(v))
        if info and info["seconds"] > MAX_SECONDS:
            raise SystemExit(f"{v} は {info['seconds']:.0f} 秒あります。1本に1回の動作だけを入れてください"
                             "（サーブは tools/find_serves.py で切り出せます）")
        if info and info["fps"] > fps + 1:
            raise SystemExit(f"{v} は {info['fps']:.0f}fps です。--fps {fps:g} では時間の指標が狂います")
        if info and info["fps"] < fps - 1:
            print(f"   {v.name}: 動画は {info['fps']:.0f}fps、撮影は {fps:g}fps（スロー撮影）として測ります")
        with open(v, "rb") as f:
            mark = hashlib.file_digest(f, "sha256").hexdigest()[:8]
        if mark in marks:
            raise SystemExit(f"同じ動画が2回入っています: {videos[marks.index(mark)]} と {v}")
        marks.append(mark)
    return marks


@contextmanager
def cloud(method: str):
    """Modal を1回だけ起動し、動画1本を復元して {ファイル名: 中身} を返す関数を渡す。

    `modal run` を本数ぶん並べてはいけない。GVHMR 側は Web の窓口を決まった名前で
    登録するので、同時に起動すると「使用中」で落ちるものが出る（実測で5本中1本）。
    """
    from modal.exception import AlreadyExistsError
    # Modal のクライアントが接続を閉じ忘れたという通知。1本ごとに出るが、結果には影響しない
    logging.getLogger("asyncio").addFilter(lambda r: "Unclosed connection" not in r.getMessage())
    mod = importlib.import_module(f"backend.{BACKENDS[method][0]}")
    try:
        with mod.app.run():
            print(f"   処理の記録: {mod.app.get_dashboard_url()}", flush=True)
            yield lambda video: mod.reconstruct.remote(video.read_bytes(), video.name)
    except AlreadyExistsError:
        raise SystemExit("別の復元が動いています。終わってから、もう一度実行してください") from None


def reconstruct(videos: list[Path], out: Path, method: str, fps: float) -> list[Path]:
    """動画を同時に復元し、関節列のパスを動画の順に返す。

    置き場所の名前に、動画の中身から作った印を入れる。途中で失敗しても、同じコマンドを
    もう一度実行すれば済んだ分は飛ばす。同じ名前の別の動画と取り違えることもない。
    """
    marks = check_videos(videos, fps)
    results = [out / f"{v.stem}-{m}" / BACKENDS[method][1] for v, m in zip(videos, marks)]
    todo = [(v, r) for v, r in zip(videos, results) if not r.exists()]
    if len(todo) < len(videos):
        print(f"   {len(videos) - len(todo)}本は復元済みなので飛ばします")
    if not todo:
        return results
    start = time.monotonic()

    def run(job: tuple[Path, Path]) -> bool:
        video, result = job
        try:
            files = send(video)
        except Exception as e:      # 1本の失敗で、ほかの本を捨てない
            print(f"   ❌ {video.name}: {type(e).__name__} {str(e)[:200]}", flush=True)
            return False
        result.parent.mkdir(parents=True, exist_ok=True)
        # 関節列は最後に書く。これがあることを「済み」の印にしているため
        for name in sorted(files, key=lambda n: n == result.name):
            if not name.startswith("_"):
                (result.parent / name).write_bytes(files[name])
        lost = int(files.get("_lost") or 0) + int(files.get("_missing") or 0)
        print(f"   ✅ {video.name}（開始から {(time.monotonic() - start) / 60:.1f} 分）"
              + (f" ⚠️ {lost} フレームで人物を見失い、前後の値で埋めました" if lost else ""), flush=True)
        return True

    print(f"{len(todo)}本を同時に復元します（数分かかります）", flush=True)
    with cloud(method) as send, ThreadPoolExecutor(PARALLEL) as pool:
        failed = [v.name for (v, _), ok in zip(todo, pool.map(run, todo)) if not ok]
    if failed:
        raise SystemExit(f"{len(failed)}本の復元に失敗したので、まだ何も記録していません（{'、'.join(failed)}）。"
                         "同じコマンドをもう一度実行すると、失敗した分だけやり直します")
    return results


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
    # 同じスイングを2回数えると、ばらつきが小さく見えて「変わった」と言いすぎる
    new, seen = [np.load(j) for j in joints], [np.load(d / s["file"]) for s in ses["swings"]]
    for src, J in zip(joints, new):
        if any(np.array_equal(J, K) for K in seen):
            raise SystemExit(f"{src} は記録済みです。同じ動作を2回は数えられません")
        seen.append(J)
    d.mkdir(parents=True, exist_ok=True)
    for src, J in zip(joints, new):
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
    if after not in days or (before and (before not in days or before >= after)):
        raise SystemExit(f"その日の記録がありません（記録: {', '.join(days) or 'なし'}）")
    before = before or next((x for x in reversed(days) if x < after), None)
    b = load(student, after, store)
    a = load(student, before, store) if before else None      # 最初の1回は、比べる相手がいない
    res = progress.compare(a, b) if a else progress.first(b)
    d = domains.get((a or b)["domain"])

    def side(ses: dict) -> dict:
        # 競技はその回のものを使う（違う競技どうしでも、断りのレポートは出す）
        i = progress.representative(ses, progress.progress_metrics(ses["domain"], ses["view"]))
        sw = ses["swings"][i]
        J = steady(np.load(base / ses["date"] / sw["file"]), ses["fps"], ses["method"])
        ph = {k: sw["metrics"]["phases"][k] for k in domains.get(ses["domain"]).report_phases}
        return {"date": ses["date"], "n": len(ses["swings"]), "swing": i + 1,
                "poses": progress.pose_images(J, ph)}

    return {"student": student, "domain_label": short(d.label), "view": short(d.views[(a or b)["view"]]),
            "method": b["method"], "fps": b["fps"], "comment": comment, "demo": demo,
            "phase_labels": d.phase_labels, "before": side(a) if a else None, "after": side(b), **res}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add", help="1回ぶんを記録する")
    p.add_argument("--student", required=True)
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--view", required=True, help="撮る向き。" + " ／ ".join(
        f"{n}: {_views(n)}" for n in domains.names()))
    p.add_argument("--fps", type=float, required=True, help="撮影フレームレート")
    p.add_argument("--domain", default="tennis_serve", choices=domains.names(), help="競技（既定はテニス）")
    p.add_argument("--method", choices=BACKENDS, help="復元の手法。--videos のときに必要")
    p.add_argument("--focus", help="今日のテーマにする指標")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--videos", nargs="+", type=Path)
    g.add_argument("--joints", nargs="+", type=Path)
    p = sub.add_parser("report", help="直近の2回を比べる。1回目なら、その日の数字だけを出す")
    p.add_argument("--student", required=True)
    p.add_argument("--before")
    p.add_argument("--after")
    p.add_argument("--comment", default="", help="コーチのコメント（画面でも書ける）")
    args = ap.parse_args()

    if args.cmd == "add":
        check(args.domain, args.view, args.focus)
        joints = args.joints
        if args.videos:
            if not args.method:
                raise SystemExit("--method を選んでください: gvhmr（サーブ）か sam3d（商用を目指すもの）")
            joints = reconstruct(args.videos, STORE / _safe(args.student) / args.date / "recon",
                                 args.method, args.fps)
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
        if not rep["before"] and r["after_mean"] is not None:
            print(f"   {'★' if r['focus'] else ' '} {r['label']}: {r['after_mean']:.{r['digits']}f} {r['unit']}")
        elif r.get("diff") is not None:
            print(f"   {'★' if r['focus'] else ' '} {r['label']}: {r['before_mean']:.{r['digits']}f} → "
                  f"{r['after_mean']:.{r['digits']}f} {r['unit']}  [{r['verdict']}]")
    print(f"→ http://127.0.0.1:8123/report.html?student={args.student}")


if __name__ == "__main__":
    main()
