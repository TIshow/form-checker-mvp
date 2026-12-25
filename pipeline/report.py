"""レッスンのレポート。前回との比較と、AIの文章（coach.json）をまとめて、画面に渡す形にする。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import domains
from analysis import lesson_coach, progress
from core.skeleton import SIDED
from domains.base import short
from pipeline.files import LESSONS, PAGES, write_json
from pipeline.reconstruction import steady
from pipeline.records import folder_of, load, previous, recorded


def read_json(path: Path, how: str) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise SystemExit(f"{path} がありません。{how}") from None


def up_to_date(pair: dict, ses: dict) -> bool:
    """並べて見るページの数字が、いまの記録と同じか。"""
    return lesson_coach.stamp(pair["rows"], "mine") == lesson_coach.stamp(progress.table(ses), "mine")


def lesson_material(folder: str, name: str | None, about: str, store: Path = LESSONS,
                    pages: Path = PAGES) -> tuple[lesson_coach.Material, list[Path]]:
    """(材料, 書き込む場所)。name は、並べたデータの名前（web/data/compare/<name>）。"""
    pair = read_json(pages / "compare" / name / "set.json", "先に tools/compare_lesson.py で作ってください") if name else None
    folder = pair["lesson"] if pair else folder.strip("/")
    where = Path(store) / folder
    ses = read_json(where / "session.json", "先に tools/lesson.py add で記録してください")
    rows = pair["rows"] if pair else progress.table(ses)
    if pair and not up_to_date(pair, ses):
        raise SystemExit("記録の数字が、並べたデータより新しくなっています。tools/compare_lesson.py で作り直してください")
    past = previous(ses["student"], ses["date"], ses["domain"], ses["view"], store)
    evidence, papers = domains.evidence(ses["domain"])
    ref = pair and pair["ref"]
    m = lesson_coach.Material(ses, rows, evidence, papers, about=about, change=progress.compare(past, ses) if past else None,
                              ref_label=ref and ref["label"], ref_turned=bool(ref) and any(c.get("turned") for c in ref["clips"]))
    return m, [where, *([pages / "compare" / name] if name else [])]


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
    return lesson_coach.without_reference(c)


def scenes(coach: dict, ses: dict, folder: Path) -> list[dict]:
    """AIレポートの「いちばん直したいところ」が指している場面の姿勢。文章の横に図で出す。"""
    d, out = domains.get(ses["domain"]), []
    key, words = getattr(d, "reach", {}).get(ses["view"], (None, ""))
    for s in coach["main"]["see"]:
        sw = ses["swings"][s["stroke"] - 1]
        m, J = sw["metrics"], steady(np.load(folder / sw["file"]), ses["fps"], ses["method"])
        side = SIDED["wrist"][0 if m.get(d.side_key) == "R" else 1]
        out.append({**s, "pose": progress.pose_images(J, {"": m["phases"][s["phase"]]})[""], "wrist": side,
                    "reach": f"{words}{m[key]:.0f}cm" if s["phase"] == d.key_phase and m.get(key) is not None else ""})
    return out


def build_reports(student: str, before: str | None = None, after: str | None = None,
                  comment: str = "", store: Path = LESSONS) -> list[dict]:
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
            J = steady(np.load(folder_of(student, ses["date"], domain, view, store) / sw["file"]), ses["fps"], ses["method"])
            return {"date": ses["date"], "n": len(ses["swings"]), "swing": i + 1,
                    "poses": progress.pose_images(J, {k: sw["metrics"]["phases"][k] for k in d.report_phases})}

        folder = folder_of(student, after, domain, view, store)
        coach = written(folder, b)
        return {"student": student, "folder": str(folder.relative_to(store)), "domain_label": short(d.label), "unit": d.unit, "view": short(d.views[view]),
                "method": b["method"], "fps": b["fps"], "comment": comment, "note": note,
                "coach": coach and {**coach, "scenes": scenes(coach, b, folder)},
                "phase_labels": d.phase_labels, "before": side(a) if a else None, "after": side(b), **res}

    return [one(domain, view) for day, domain, view in all_ if day == after]


def write_report(student: str, before: str | None = None, after: str | None = None, comment: str = "",
                 store: Path = LESSONS, pages: Path = PAGES) -> list[dict]:
    """レポートを作り直して、画面が読む場所（web/data/lessons/<生徒>/report.json）に置く。"""
    reps = build_reports(student, before, after, comment, store)
    write_json(pages / "lessons" / student / "report.json", {"reports": reps}, indent=1)
    return reps
