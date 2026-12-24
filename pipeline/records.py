"""レッスンの記録（`lessons/<生徒>/<日付>/<競技>-<向き>/`）。

比べてよいのは、同じ打ち方・同じ向き・同じ手法・同じレンズの記録どうしだけ。条件が違うものを足そうとすると止まる。
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np

import analysis
import domains
from analysis import progress
from domains.base import short
from domains.tennis_stroke import stroke_of
from pipeline.files import LESSONS, write_json
from pipeline.reconstruction import CHOICES, method_name, reconstruct, steady
from pipeline.strokes import KINDS
from pipeline.video import LENS_MM, video_info

#: --clips から使う本数の上限。打ち方ごと
LIMIT = 10


def safe(name: str) -> str:
    """生徒の記号。フォルダの名前になるので、ほかの場所を指せないようにする。"""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
        raise SystemExit(f"--student は半角英数字と - _ だけにしてください: {name!r}")
    return name


def views_of(domain: str) -> str:
    """その競技で選べる撮る向き。説明やエラーに出す文。"""
    return "、".join(f"{k}={v}" for k, v in domains.get(domain).views.items())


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


def add(student: str, day: str, view: str, fps: float, joints: list[Path], domain: str,
        focus: str | None = None, store: Path = LESSONS, known: list[dict] | None = None,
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
    d = folder_of(student, day, domain, view, store)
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
    write_json(path, ses, indent=1)
    return ses


def _forget(folder: Path) -> None:
    """記録を捨てる。AIレポート（coach.json）は残す。数字が変わっていれば、載せるときに外れる（`written`）。"""
    for old in [*folder.glob("swing_*.npy"), folder / "session.json"]:
        old.unlink(missing_ok=True)


def recorded(student: str, store: Path = LESSONS) -> list[tuple[str, str, str]]:
    """その生徒の記録の一覧 (日付, 競技, 向き)。日付の順、同じ日の中は競技の並び順。"""
    found = [(p.parents[1].name, *p.parent.name.split("-")) for p in
             (Path(store) / safe(student)).glob("*/*/session.json")]
    return sorted(found, key=lambda r: (r[0], domains.names().index(r[1]), r[2]))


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
              focus: str | None = None, store: Path = LESSONS, redo: bool = False) -> list[dict]:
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
    results = reconstruct(videos, Path(store) / safe(student) / day / "recon", method, cut["fps"], lens)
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
            _forget(folder_of(student, day, name, cut["view"], store))
    return [add(student, day, cut["view"], cut["fps"], [r for r, _ in groups[name]], name, focus, store,
                [k for _, k in groups[name]], lens=lens) for name in names if name in groups]


def add_videos(student: str, day: str, view: str, fps: float, videos: list[Path], domain: str, method: str,
               focus: str | None = None, lens: float = LENS_MM, store: Path = LESSONS, redo: bool = False) -> dict:
    """1本に1回の動作だけが入った動画（サーブ、ゴルフなど）を復元し、記録する。"""
    check(domain, view, focus, method_name(method))
    joints = reconstruct(videos, Path(store) / safe(student) / day / "recon", method, fps, lens)
    return add(student, day, view, fps, joints, domain, focus, store, redo=redo, lens=lens)
