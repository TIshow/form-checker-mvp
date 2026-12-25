"""レッスンの記録（`lessons/<生徒>/<日付>/<競技>-<向き>/`）。

比べてよいのは、同じ打ち方・同じ向き・同じ手法・同じレンズの記録どうしだけ。条件が違うものを足そうとすると止まる。
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np

import analysis
import domains
from analysis import progress
from core.skeleton import PELVIS
from domains.base import short
from domains.tennis_stroke import stroke_of
from pipeline.files import LESSONS, write_json
from pipeline.reconstruction import CHOICES, method_name, reconstruct, steady
from pipeline.strokes import KINDS, VIEWS, hit_near, mark_of
from pipeline.video import LENS_MM, video_info

#: --clips から使う本数の上限。打ち方ごと
LIMIT = 10
#: 動画から打球を見つけて記録する打ち方と、見つけたときの種類（`strokes.kind_of`）
STROKES = {"tennis_forehand": "forehand", "tennis_backhand": "backhand", "tennis_serve": "overhead"}
#: 1つの記録の中で揃える撮り方と、その呼び名。違うものを混ぜると、数字の違いがフォームの違いに見える
ALIKE = {"fps": "撮影フレームレート", "method": "3D復元の手法", "lens_mm": "レンズ"}


def safe(name: str) -> str:
    """生徒の記号。フォルダの名前になるので、ほかの場所を指せないようにする。"""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
        raise SystemExit(f"生徒の記号は、半角英数字と - _ だけにしてください: {name!r}")
    return name


def views_of(domain: str) -> str:
    """その競技で選べる撮る向き。説明やエラーに出す文。"""
    return "、".join(f"{k}={v}" for k, v in domains.get(domain).views.items())


def strokes_from(view: str) -> list[str]:
    """その向きから撮った動画で、測れる打ち方。"""
    return [name for name in STROKES if view in domains.get(name).views]


def check(domain: str, view: str, focus: str | None, method: str) -> None:
    """撮り方とテーマの指定が、その競技で使えるか。**復元の前に**確かめる（1本に数分かかる）。"""
    d = domains.get(domain)
    if view not in d.views:
        raise SystemExit(f"--view は{short(d.label)}では次から選んでください: {views_of(domain)}")
    keys = progress.progress_metrics(domain, view, method)
    if focus and focus not in keys:
        raise SystemExit(f"--focus はこの向きと手法（{method}）で測れる指標から選んでください: {', '.join(keys)}")


def folder_of(student: str, day: str, domain: str, view: str, store: Path = LESSONS) -> Path:
    """記録の置き場所。1日の中で、打ち方と撮る向きの組ごとに分ける。"""
    return Path(store) / safe(student) / date.fromisoformat(day).isoformat() / f"{domain}-{view}"


def _rest(folder: Path, gone: Callable[[dict], bool] = lambda s: False) -> dict | None:
    """いまの記録から、gone にあてはまる打球を除いたもの。1本も残らなければ None。"""
    try:
        ses = json.loads((folder / "session.json").read_text())
    except FileNotFoundError:
        return None
    ses["swings"] = [s for s in ses["swings"] if not gone(s)]
    return ses if ses["swings"] else None


def _same_way(ses: dict | None, head: dict) -> None:
    """いまの記録に足してよいか。撮り方が違えば止める。"""
    odd = [f"{ALIKE.get(k, k)}が {ses.get(k)} と {v}" for k, v in head.items() if ses and ses.get(k) != v]
    if odd:
        raise SystemExit(f"{head['date']} の{short(domains.get(head['domain']).label)}の記録とは撮り方が違うので、"
                         f"1つにまとめられません（{'、'.join(odd)}）")


def add(student: str, day: str, view: str, fps: float, joints: list[Path], domain: str,
        focus: str | None = None, store: Path = LESSONS, known: list[dict | None] | None = None,
        redo: bool = False, lens: float | None = None, came: list[dict] | None = None) -> dict:
    """関節列を1回ぶんの記録として保存する。同じ日に足すと、続きとして加わる。

    known は1本ごとの、音などで分かっている局面（`analysis.analyze`）。無い打球は None。came は1本ごとの出どころで、
    clip が1本の動画の場所、video が元の動画の印（`strokes.mark_of`）。関節列から直接記録したときだけ、無い。
    redo なら、その日の同じ競技・同じ向きの記録を捨てて作り直す（復元の結果は残る）。
    """
    kinds = {progress.kind_of_file(j) for j in joints}
    if len(kinds) != 1 or not kinds <= set(progress.METHODS):
        raise SystemExit(f"関節列は1つの手法に揃えてください（{'、'.join(n for _, n in CHOICES.values())} のどれか）")
    method = progress.METHODS[kinds.pop()]
    check(domain, view, focus, method)
    d = folder_of(student, day, domain, view, store)
    head = {"student": student, "date": day, "domain": domain, "view": view, "fps": fps, "method": method, "lens_mm": lens}
    ses = (not redo and _rest(d)) or {**head, "focus": None, "swings": []}
    _same_way(ses, head)
    if focus:
        ses["focus"] = focus
    # 同じスイングを2回数えると、ばらつきが小さく見えて「変わった」と言いすぎる
    new, seen = [np.load(j) for j in joints], [np.load(d / s["file"]) for s in ses["swings"]]
    for src, J in zip(joints, new):
        if any(np.array_equal(J, K) for K in seen):
            raise SystemExit(f"{src} は記録済みです。同じ動作を2回は数えられません（作り直すときは --redo）")
        seen.append(J)
    if redo:
        forget(d)
    d.mkdir(parents=True, exist_ok=True)
    number = 1 + max((int(Path(s["file"]).stem.split("_")[1]) for s in ses["swings"]), default=0)
    for i, (src, J) in enumerate(zip(joints, new)):
        extra = {"known": known[i]} if known and known[i] else {}
        m = analysis.analyze(steady(J, fps, head["method"]), fps, domain, **extra)[0]
        name = f"swing_{number + i:02d}.npy"
        np.save(d / name, J)
        ses["swings"].append({"file": name, "source": str(src), **(came[i] if came else {}), **extra, "metrics": m})
    write_json(d / "session.json", ses, indent=1)
    return ses


def forget(folder: Path, gone: Callable[[dict], bool] = lambda s: True) -> None:
    """記録のうち、gone にあてはまる打球を捨てる。

    AIレポート（coach.json）は残す。数字が変わっていれば、載せるときに外れる（`report.written`）。
    """
    rest = _rest(folder, gone)
    keep = {s["file"] for s in rest["swings"]} if rest else set()
    for old in folder.glob("swing_*.npy"):
        if old.name not in keep:
            old.unlink()
    if rest:
        write_json(folder / "session.json", rest, indent=1)
    else:
        (folder / "session.json").unlink(missing_ok=True)


def recorded(student: str, store: Path = LESSONS) -> list[tuple[str, str, str]]:
    """その生徒の記録の一覧 (日付, 競技, 向き)。日付の順、同じ日の中は競技の並び順。"""
    found = [(p.parents[1].name, *p.parent.name.split("-")) for p in
             (Path(store) / safe(student)).glob("*/*/session.json")]
    return sorted(found, key=lambda r: (r[0], domains.names().index(r[1]), r[2]))


def made_from(mark: str, store: Path = LESSONS) -> list[tuple[str, str]]:
    """この動画（`strokes.mark_of`）の打球を記録してある (生徒, 日付)。"""
    return sorted({(p.parents[2].name, p.parents[1].name) for p in Path(store).glob("*/*/*/session.json")
                   if any(s.get("video") == mark for s in json.loads(p.read_text())["swings"])})


def load(student: str, day: str, domain: str, view: str, store: Path = LESSONS) -> dict:
    return json.loads((folder_of(student, day, domain, view, store) / "session.json").read_text())


def previous(student: str, day: str, domain: str, view: str, store: Path = LESSONS, before: str | None = None) -> dict | None:
    """同じ打ち方・同じ向きの、1つ前の記録。before を渡すと、その日のもの。無ければ None。"""
    same = [r for r in recorded(student, store) if r[1:] == (domain, view) and (r[0] == before if before else r[0] < day)]
    return load(student, *same[-1], store) if same else None


def pick(strokes: list[dict], drop: set[int], limit: int) -> list[dict]:
    """復元に回す打球。多いときは、その日の始めから終わりまで均等に選ぶ。"""
    unknown = drop - {c["no"] for c in strokes}
    if unknown:
        raise SystemExit(f"--drop の番号が一覧にありません: {', '.join(map(str, sorted(unknown)))}")
    out = []
    for kind in (*KINDS, None):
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
              focus: str | None = None, store: Path = LESSONS, redo: bool = False,
              say: Callable[[str], None] = lambda text: print(f"   ⚠️ {text}"),
              tell: Callable = lambda video, part, state: None) -> list[dict]:
    """切り出した打球（`strokes.cut`）を復元し、打ち方ごとに分けて記録する。focus は、それを測れる打ち方にだけ付ける。

    redo なら、同じ動画から前に記録した打球を、今回選んだものに入れ替える。ほかの動画の打球は残る。
    say には、外した打球などの知らせを1つずつ渡す。tell は `reconstruction.reconstruct` と同じ。
    """
    try:
        cut = json.loads((clips / "strokes.json").read_text())
    except FileNotFoundError:
        raise SystemExit(f"{clips} に strokes.json がありません。先に tools/find_strokes.py で切り出してください") from None
    called, lens, mark = method_name(method), cut["lens_mm"], cut["mark"]
    again = lambda s: redo and s.get("video") == mark          # 同じ動画から、前に記録したもの
    folders = {name: folder_of(student, day, name, cut["view"], store) for name in strokes_from(cut["view"])}
    themes = {name: focus if focus in progress.progress_metrics(name, cut["view"], called) else None for name in folders}
    if focus and not any(themes.values()):
        raise SystemExit(f"--focus の {focus} は、{VIEWS[cut['view']]}からでは測れません")
    for name, folder in folders.items():
        _same_way(_rest(folder, again), {"date": day, "domain": name, "fps": cut["fps"], "method": called, "lens_mm": lens})
    chosen = pick(cut["strokes"], drop, limit)
    if not chosen:
        raise SystemExit("記録できる打球がありません")
    videos = [clips / c["clip"] for c in chosen]
    results = reconstruct(videos, Path(store) / safe(student) / day / "recon", method, cut["fps"], lens, tell=tell)
    groups: dict[str, list] = {}
    for c, video, result in zip(chosen, videos, results):
        J = steady(np.load(result), cut["fps"], called)
        name = stroke_of(J, cut["hand"], c["contact_in_clip"] * cut["fps"])     # 2D の目安ではなく、3D の動きで決める
        if not same_person(result, video, c, cut["fps"]):
            say(f"{c['no']}番は、別の人が復元されたので外しました")
        elif name is None:
            say(f"{c['no']}番は、フォアかバックか分からないので外しました")
        elif name not in folders:
            say(f"{c['no']}番はサーブです。{VIEWS[cut['view']]}からでは測れないので外しました")
        else:
            if STROKES[name] != c["kind"]:
                say(f"{c['no']}番は、3Dの動きを見て{short(domains.get(name).label).split()[-1]}として記録しました")
            groups.setdefault(name, []).append((result, {"contact": c["contact_in_clip"]}, {"clip": str(video.resolve()), "video": mark}))
    if not groups:
        raise SystemExit("選んだ打球は、どれも記録できませんでした。別の人が写っているか、振っていない動きの疑いがあります")
    if redo:
        for folder in folders.values():
            forget(folder, again)
    done = []
    for name in STROKES:
        if name in groups:
            joints, known, came = map(list, zip(*groups[name]))
            done.append(add(student, day, cut["view"], cut["fps"], joints, name, themes[name], store, known, lens=lens, came=came))
    return done


def _heard(video: Path, joints: Path, fps: float, domain: str) -> dict | None:
    """打球音で決めた打点。3Dの動きから見た打点の近くに、鋭い音が無ければ None。スロー撮影の動画は、音もゆっくりなので使わない。"""
    info, kind = video_info(str(video)), progress.kind_of_file(joints)
    if not info or abs(info["fps"] - fps) > 1:
        return None
    c = analysis.analyze(steady(np.load(joints), fps, progress.METHODS[kind]), fps, domain)[0]["phases"]["contact"]
    seen = np.load(joints if kind in progress.IN_CAMERA else joints.with_name("gv_cam_joints.npy"))      # カメラから見た位置
    at = hit_near(video, c / fps, float(np.linalg.norm(seen[c, PELVIS])))
    return None if at is None else {"contact": at}


def add_videos(student: str, day: str, view: str, fps: float, videos: list[Path], domain: str, method: str,
               focus: str | None = None, lens: float = LENS_MM, store: Path = LESSONS, redo: bool = False) -> dict:
    """1本に1回の動作だけが入った動画（サーブ、ゴルフなど）を復元し、記録する。"""
    check(domain, view, focus, method_name(method))
    joints = reconstruct(videos, Path(store) / safe(student) / day / "recon", method, fps, lens)
    came = [{"clip": str(v.resolve()), "video": mark_of(v)} for v in videos]
    known = [_heard(v, j, fps, domain) for v, j in zip(videos, joints)] if domain in STROKES else None
    return add(student, day, view, fps, joints, domain, focus, store, known, redo=redo, lens=lens, came=came)
