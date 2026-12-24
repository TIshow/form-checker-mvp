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
import hashlib
import importlib
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis  # noqa: E402
import domains  # noqa: E402
from analysis import lesson_coach, progress  # noqa: E402
from core.combine import combine  # noqa: E402
from core.filter import temporal_smooth, window_for  # noqa: E402
from core.geometry import focal_px  # noqa: E402
from core.skeleton import SIDED  # noqa: E402
from core.surface import outline  # noqa: E402
from domains.base import short  # noqa: E402
from domains.tennis_stroke import stroke_of  # noqa: E402
from tools.find_strokes import KINDS, LENS_MM, person_boxes  # noqa: E402
from tools.make_compare import sanitize  # noqa: E402
from tools.videoinfo import video_info  # noqa: E402

STORE = ROOT / "lessons"
WEB = ROOT / "web" / "data" / "lessons"
#: クラウドで動かす復元 -> (backend/ のモジュール, 出てくる関節列)
BACKENDS = {"gvhmr": ("reconstruct", "gv_joints.npy"),
            "sam3d": ("reconstruct_sam3d", "s3_joints.npy")}
#: --method -> (動かす復元を順番に, 記録する関節列)。両方のときは core/combine.py で1つにする
CHOICES = {"both": (("sam3d", "gvhmr"), "gs_joints.npy"),
           **{k: ((k,), joints) for k, (_, joints) in BACKENDS.items()}}
#: 同時に動かす復元の数。Modal の無料プランで同時に使える GPU が10台
PARALLEL = 10
#: --clips から使う本数の上限。打ち方ごと
LIMIT = 10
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


def method_name(choice: str) -> str:
    """--method の値から、レポートに出す手法の名前。"""
    return progress.METHODS[progress.kind_of_file(CHOICES[choice][1])]


def check(domain: str, view: str, focus: str | None, method: str) -> None:
    """撮り方とテーマの指定が、その競技で使えるか。**復元の前に**確かめる（1本に数分かかる）。"""
    d = domains.get(domain)
    if view not in d.views:
        raise SystemExit(f"--view は{short(d.label)}では次から選んでください: {_views(domain)}")
    keys = progress.progress_metrics(domain, view, method)
    if focus and focus not in keys:
        raise SystemExit(f"--focus はこの向きと手法（{method}）で測れる指標から選んでください: {', '.join(keys)}")


def check_videos(videos: list[Path], fps: float) -> list[str]:
    """復元の前に分かる間違いを止め、動画の中身から作った印を返す。"""
    marks: list[str] = []
    for v in videos:
        if not v.is_file():
            raise SystemExit(f"動画がありません: {v}")
        info = video_info(str(v))
        if info and info["seconds"] > MAX_SECONDS:
            raise SystemExit(f"{v} は {info['seconds']:.0f} 秒あります。1本に1回の動作だけを入れてください"
                             "（ストロークは tools/find_strokes.py、サーブは tools/find_serves.py で切り出せます）")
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


def folder_name(video: Path, mark: str, lens: float | None) -> str:
    """復元の結果の置き場所。動画の中身かレンズが変わったら、別の場所になる。"""
    return f"{video.stem}-{mark}" if lens is None else f"{video.stem}-{lens:g}mm-{mark}"


@contextmanager
def cloud(parts: tuple[str, ...]):
    """Modal を1回だけ起動し、動画1本を1つの手法で復元して {ファイル名: 中身} を返す関数を渡す。

    `modal run` を本数ぶん並べてはいけない。GVHMR 側は Web の窓口を決まった名前で
    登録するので、同時に起動すると「使用中」で落ちるものが出る（実測で5本中1本）。
    """
    from modal.exception import AlreadyExistsError
    # Modal のクライアントが接続を閉じ忘れたという通知。1本ごとに出るが、結果には影響しない
    logging.getLogger("asyncio").addFilter(lambda r: "Unclosed connection" not in r.getMessage())
    mods = {p: importlib.import_module(f"backend.{BACKENDS[p][0]}") for p in parts}
    try:
        with ExitStack() as running:
            for mod in mods.values():
                running.enter_context(mod.app.run())
                print(f"   処理の記録: {mod.app.get_dashboard_url()}", flush=True)
            yield lambda part, video, boxes, lens: mods[part].reconstruct.remote(
                video.read_bytes(), video.name, boxes=boxes, lens_mm=lens)
    except AlreadyExistsError:
        raise SystemExit("別の復元が動いています。終わってから、もう一度実行してください") from None


def body_surface(folder: Path) -> np.ndarray:
    """SAM 3D Body が出した体の表面。関節列と同じカメラ座標 [m]、(F, 頂点, 3)。"""
    return np.load(folder / "s3_vertices.npy") / 1e4 + np.load(folder / "s3_cam_t.npy")[:, None]


def box_for(video: Path, folder: Path, lens: float | None) -> list:
    """復元に渡す、人を囲む枠。先に SAM 3D Body が済んでいれば、その体の表面にぴったり合わせる。

    GVHMR は枠の大きさから距離を決めるので、枠が揺れると体が前後に揺れる。
    """
    if (folder / "s3_vertices.npy").exists():
        info = video_info(str(video))
        size = info["width"], info["height"]
        boxes = outline(body_surface(folder), focal_px(*size, lens), size)
    else:
        boxes = person_boxes(video)
    return boxes.round(1).tolist()


def reconstruct(videos: list[Path], out: Path, method: str, fps: float, lens: float | None = None) -> list[Path]:
    """動画を同時に復元し、関節列のパスを動画の順に返す。lens が None なら、手法の既定値（レンズが分からない映像）。

    途中で失敗しても、同じコマンドをもう一度実行すれば、済んだ分は飛ばす。
    """
    marks, (parts, name) = check_videos(videos, fps), CHOICES[method]
    results = [out / folder_name(v, m, lens) / name for v, m in zip(videos, marks)]
    todo = [(v, r) for v, r in zip(videos, results) if not r.exists()]
    if len(todo) < len(videos):
        print(f"   {len(videos) - len(todo)}本は復元済みなので飛ばします")
    for video, _ in todo:
        person_boxes(video)                         # 人が写っていない動画は、クラウドを起動する前に止める
    start, failed = time.monotonic(), []

    def run(job: tuple[Path, Path]) -> None:
        video, result = job
        part = None
        try:
            for part in parts:
                done = result.with_name(BACKENDS[part][1])
                if not done.exists():
                    _save(send(part, video, box_for(video, done.parent, lens), lens), done)
                    print(f"   ✅ {video.name} {method_name(part)}（開始から {(time.monotonic() - start) / 60:.1f} 分）", flush=True)
            if method == "both":
                np.save(result, combine(np.load(result.with_name("gv_cam_joints.npy")),
                                        np.load(result.with_name("s3_joints.npy")), fps))
        except Exception as e:      # 1本の失敗で、ほかの本を捨てない
            print(f"   ❌ {video.name} {method_name(part)}: {type(e).__name__} {str(e)[:200]}", flush=True)
            failed.append(video.name)

    if todo:
        print(f"{len(todo)}本を同時に復元します（数分かかります）", flush=True)
        with cloud(parts) as send, ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(run, todo))
    if failed:
        raise SystemExit(f"{len(failed)}本の復元に失敗したので、まだ何も記録していません（{'、'.join(sorted(failed))}）。"
                         "同じコマンドをもう一度実行すると、失敗した分だけやり直します")
    return results


def _save(files: dict, joints: Path) -> None:
    """クラウドから届いたファイルを置く。関節列は最後に書く。これがあることを「済み」の印にしているため。"""
    joints.parent.mkdir(parents=True, exist_ok=True)
    for file in sorted(files, key=lambda n: n == joints.name):
        if not file.startswith("_"):
            (joints.parent / file).write_bytes(files[file])
    lost = int(files.get("_missing") or 0)
    if lost:
        print(f"   ⚠️ {joints.parent.name}: {lost} コマで体を推定できず、前の値で埋めました", flush=True)


def steady(joints: np.ndarray, fps: float, method: str) -> np.ndarray:
    """計測と表示に使う関節列。保存するのは生のほう。"""
    return temporal_smooth(joints, window_for(fps, SMOOTH_TO_FPS.get(method)))


def _folder(student: str, day: str, domain: str, view: str, store: Path) -> Path:
    """記録の置き場所。1日の中で、打ち方と撮る向きの組ごとに分ける。"""
    return Path(store) / _safe(student) / date.fromisoformat(day).isoformat() / f"{domain}-{view}"


def add(student: str, day: str, view: str, fps: float, joints: list[Path], domain: str,
        focus: str | None = None, store: Path = STORE, known: list[dict] | None = None,
        redo: bool = False, lens: float | None = None) -> dict:
    """関節列を1回ぶんの記録として保存する。同じ日に足すと、続きとして加わる。

    known は1本ごとの、音などで分かっている局面（`analysis.analyze_json`）。
    redo なら、その日の同じ競技・同じ向きの記録を捨てて作り直す（復元の結果は残る）。
    """
    kinds = {progress.kind_of_file(j) for j in joints}
    if len(kinds) != 1 or not kinds <= set(progress.METHODS):
        raise SystemExit(f"関節列は1つの手法に揃えてください（{'、'.join(n for _, n in CHOICES.values())} のどれか）")
    method = progress.METHODS[kinds.pop()]
    check(domain, view, focus, method)
    d = _folder(student, day, domain, view, store)
    head = {"student": student, "date": day, "domain": domain, "view": view, "fps": fps, "method": method, "lens_mm": lens}
    path = d / "session.json"
    ses = json.loads(path.read_text()) if path.exists() and not redo else {**head, "focus": None, "swings": []}
    clash = [k for k, v in head.items() if ses.get(k) != v]
    if clash:
        raise SystemExit(f"{path} と条件が違います: {', '.join(clash)}")
    if focus:
        ses["focus"] = focus
    # 同じスイングを2回数えると、ばらつきが小さく見えて「変わった」と言いすぎる
    new, seen = [np.load(j) for j in joints], [np.load(d / s["file"]) for s in ses["swings"]]
    for src, J in zip(joints, new):
        if any(np.array_equal(J, K) for K in seen):
            raise SystemExit(f"{src} は記録済みです。同じ動作を2回は数えられません（作り直すときは --redo）")
        seen.append(J)
    if redo:
        _forget(d)
    d.mkdir(parents=True, exist_ok=True)
    for i, (src, J) in enumerate(zip(joints, new)):
        extra = {"known": known[i]} if known else {}
        m = analysis.analyze_json(steady(J, fps, head["method"]), fps, domain, **extra)["metrics"]
        name = f"swing_{len(ses['swings']) + 1:02d}.npy"
        np.save(d / name, J)
        ses["swings"].append({"file": name, "source": str(src), **extra, "metrics": m})
    _dump(path, ses)
    return ses


def _forget(folder: Path) -> None:
    """記録を捨てる。AIレポート（coach.json）は残す。数字が変わっていれば、載せるときに外れる（`written`）。"""
    for old in [*folder.glob("swing_*.npy"), folder / "session.json"]:
        old.unlink(missing_ok=True)


# -- ラリーから切り出した打球 --------------------------------------------------
def pick(strokes: list[dict], drop: set[int], limit: int) -> list[dict]:
    """復元に回す打球。多いときは、その日の始めから終わりまで均等に選ぶ。"""
    unknown = drop - {c["no"] for c in strokes}
    if unknown:
        raise SystemExit(f"--drop の番号が一覧にありません: {', '.join(map(str, sorted(unknown)))}")
    out = []
    for kind in ("forehand", "backhand", None):
        got = [c for c in strokes if c["clip"] and c["kind"] == kind and c["no"] not in drop]
        if len(got) > limit:
            print(f"   {KINDS.get(kind, '種類が不明の打球')}: {len(got)}本のうち{limit}本を使います（--limit で変えられます）")
            got = [got[i] for i in np.linspace(0, len(got) - 1, limit).round().astype(int)]
        out += got
    return sorted(out, key=lambda c: c["no"])


def same_person(result: Path, clip: Path, c: dict, fps: float) -> bool:
    """復元した人が、切り出したときに追っていた人か。画面に複数の人がいると入れ替わりうる。"""
    boxes, size = result.with_name("s3_boxes.npy"), video_info(str(clip))
    if not boxes.exists() or not size:
        return True
    B = np.load(boxes)
    x0, y0, x1, y1 = B[min(round(c["contact_in_clip"] * fps), len(B) - 1)]
    return bool(x0 <= c["where"][0] * size["width"] <= x1 and y0 <= c["where"][1] * size["height"] <= y1)


def add_clips(student: str, day: str, clips: Path, method: str, drop: set[int] = frozenset(), limit: int = LIMIT,
              focus: str | None = None, store: Path = STORE, redo: bool = False) -> list[dict]:
    """`tools/find_strokes.py` の切り出しを復元し、フォアとバックに分けて記録する。"""
    try:
        cut = json.loads((clips / "strokes.json").read_text())
    except FileNotFoundError:
        raise SystemExit(f"{clips} に strokes.json がありません。先に tools/find_strokes.py で切り出してください") from None
    names, called, lens = ("tennis_forehand", "tennis_backhand"), method_name(method), cut.get("lens_mm", LENS_MM)
    for name in names:
        check(name, cut["view"], focus, called)
    chosen = pick(cut["strokes"], drop, limit)
    if not chosen:
        raise SystemExit("記録できるフォアハンドとバックハンドがありません")
    videos = [clips / c["clip"] for c in chosen]
    results = reconstruct(videos, Path(store) / _safe(student) / day / "recon", method, cut["fps"], lens)
    groups: dict[str, list] = {}
    for c, video, result in zip(chosen, videos, results):
        J = steady(np.load(result), cut["fps"], called)
        name = stroke_of(J, cut["hand"])            # 2D の目安ではなく、3D の動きで決める
        if not same_person(result, video, c, cut["fps"]):
            print(f"   ⚠️ {c['no']}番は、別の人が復元されたので外しました")
        elif name is None:
            print(f"   ⚠️ {c['no']}番は、フォアかバックか分からないので外しました")
        else:
            if name != f"tennis_{c['kind']}":
                print(f"   {c['no']}番は{short(domains.get(name).label).split()[-1]}として記録します")
            groups.setdefault(name, []).append((result, {"contact": c["contact_in_clip"]}))
    if redo:
        for name in names:
            _forget(_folder(student, day, name, cut["view"], store))
    return [add(student, day, cut["view"], cut["fps"], [r for r, _ in groups[name]], name, focus, store,
                [k for _, k in groups[name]], lens=lens) for name in names if name in groups]


# -- レポート ----------------------------------------------------------------
def recorded(student: str, store: Path = STORE) -> list[tuple[str, str, str]]:
    """その生徒の記録の一覧 (日付, 競技, 向き)。日付の順、同じ日の中は競技の並び順。"""
    found = [(p.parents[1].name, *p.parent.name.split("-")) for p in
             (Path(store) / _safe(student)).glob("*/*/session.json")]
    return sorted(found, key=lambda r: (r[0], domains.names().index(r[1]), r[2]))


def load(student: str, day: str, domain: str, view: str, store: Path = STORE) -> dict:
    return json.loads((_folder(student, day, domain, view, store) / "session.json").read_text())


def previous(student: str, day: str, domain: str, view: str, store: Path = STORE, before: str | None = None) -> dict | None:
    """同じ打ち方・同じ向きの、1つ前の記録。before を渡すと、その日のもの。無ければ None。"""
    same = [r for r in recorded(student, store) if r[1:] == (domain, view) and (r[0] == before if before else r[0] < day)]
    return load(student, *same[-1], store) if same else None


def written(folder: Path, ses: dict) -> dict | None:
    """AIレポート（tools/coach.py）。記録をやり直して数字が変わっていたら、載せない。

    お手本と並べた話は外す。お手本の映像は、自分で見るためのものだから（tools/compare_lesson.py）。
    """
    try:
        c = json.loads((folder / "coach.json").read_text())
    except FileNotFoundError:
        return None
    if not lesson_coach.fits(c, progress.table(ses)):
        print(f"   ⚠️ {folder} のAIレポートは、いまの数字より前に書かれたものなので載せません")
        return None
    return {k: v for k, v in c.items() if k not in ("compared", "reference")}


def scenes(coach: dict, ses: dict, folder: Path) -> list[dict]:
    """AIレポートの「いちばん直したいところ」が指している場面の姿勢。文章の横に図で出す。"""
    d, out = domains.get(ses["domain"]), []
    key, words = getattr(d, "reach", {}).get(ses["view"], (None, ""))
    for s in coach["main"]["see"]:
        sw = ses["swings"][s["stroke"] - 1]
        m, J = sw["metrics"], steady(np.load(folder / sw["file"]), ses["fps"], ses["method"])
        side = SIDED["wrist"][0 if m.get(d.side_key) == "R" else 1]
        out.append({**s, "pose": progress.pose_images(J, {"": m["phases"][s["phase"]]})[""], "wrist": side,
                    "reach": f"{words}{m[key]:.0f}cm" if s["phase"] == "contact" and m.get(key) is not None else ""})
    return out


def build_reports(student: str, before: str | None = None, after: str | None = None,
                  comment: str = "", store: Path = STORE, demo: bool = False) -> list[dict]:
    """その日に記録した、打ち方と向きの組ごとに1つずつ。"""
    all_ = recorded(student, store)
    days = sorted({r[0] for r in all_})
    after = after or (days[-1] if days else None)
    if after not in days or (before and (before not in days or before >= after)):
        raise SystemExit(f"その日の記録がありません（記録: {', '.join(days) or 'なし'}）")

    def one(domain: str, view: str) -> dict:
        d = domains.get(domain)
        past = [r for r in all_ if r[1] == domain and (r[0] == before if before else r[0] < after)]
        b = load(student, after, domain, view, store)
        a = previous(student, after, domain, view, store, before)      # 最初の1回は、比べる相手がいない
        res = progress.compare(a, b) if a else progress.first(b)
        note = "" if a or not past else (f"前回（{past[-1][0]}）は{short(d.views[past[-1][2]])}から撮ったので、"
                                            "比べていません。同じ向きで撮ると比べられます。")

        def side(ses: dict) -> dict:
            i = progress.representative(ses, progress.progress_metrics(domain, view, ses["method"]))
            sw = ses["swings"][i]
            J = steady(np.load(_folder(student, ses["date"], domain, view, store) / sw["file"]), ses["fps"], ses["method"])
            return {"date": ses["date"], "n": len(ses["swings"]), "swing": i + 1,
                    "poses": progress.pose_images(J, {k: sw["metrics"]["phases"][k] for k in d.report_phases})}

        folder = _folder(student, after, domain, view, store)
        coach = written(folder, b)
        return {"student": student, "folder": str(folder.relative_to(store)), "domain_label": short(d.label), "view": short(d.views[view]),
                "method": b["method"], "fps": b["fps"], "comment": comment, "demo": demo, "note": note,
                "coach": coach and {**coach, "scenes": scenes(coach, b, folder)},
                "phase_labels": d.phase_labels, "before": side(a) if a else None, "after": side(b), **res}

    return [one(domain, view) for day, domain, view in all_ if day == after]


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
    p.add_argument("--view", help="撮る向き。" + " ／ ".join(f"{n}: {_views(n)}" for n in domains.names()))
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
            joints, lens = args.joints, args.lens
            if args.videos:
                lens = lens or LENS_MM
                check(args.domain, args.view, args.focus, method_name(args.method))
                joints = reconstruct(args.videos, STORE / _safe(args.student) / args.date / "recon",
                                     args.method, args.fps, lens)
            done = [add(args.student, args.date, args.view, args.fps, joints, args.domain, args.focus, redo=args.redo, lens=lens)]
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
    dest = WEB / args.student / "report.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    _dump(dest, {"reports": reps})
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
