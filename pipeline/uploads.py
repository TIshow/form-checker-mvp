"""アップロードの画面（`web/upload.html`）の裏側。入れた動画1本につき、フォルダを1つ作る（`uploads/<印>/`）。

    ready   動画が入った           → find   打球や投球を見つけて切り出す。この Mac の中だけで動く
    found   使うものを選ぶところ   → build  選んだものを3Dにして記録し、比べるページとレポートを作る。ここで初めてクラウドに送る
    done    できた                 → build  選び直す

どのスポーツの動画かは、撮り方と一緒に画面で選ぶ（`domains/sports.py`）。下の説明では、投球のことも「打球」と書く。

find と build は別のプロセスで動かす（`python -m pipeline.uploads <フォルダ> build`）。画面を閉じても、サーバーを
入れ直しても止まらない。状態は、済んだときにだけ進める。だから失敗しても途中で止めても、1つ前のところからやり直せる。

動いているかどうかは、フォルダの中の鍵（lock）で見分ける。鍵は動かしているプロセスが持ち、どう終わっても外れる。
"""
from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import domains
from analysis import lesson_coach, progress
from domains.sports import SPORT_OF, SPORTS, VIEWS
from pipeline import people, reconstruction, records, report, side_by_side, strokes
from pipeline.files import LESSONS, OUTPUT, PAGES, ROOT, UPLOADS, digest, write_json
from pipeline.video import LENS_MM, describe, ffmpeg

TYPES = (".mov", ".mp4", ".m4v")
MAX_BYTES = 8 * 10**9
#: 一度に3Dにする打球の上限
MAX_PICKS = 20
#: 「感度を上げて探し直す」の下限。背景の音は 0.3 まで、構え直しの腕は 5 前後（pipeline/strokes.py）なので、そのすぐ上
KEEN = {"min_sound": 0.45, "min_arm": 7.0}
METHOD = "both"
#: 進める段階 -> 始めてよい状態
STEPS = {"find": ("ready", "found"), "build": ("found", "done")}
WORKER = [sys.executable, "-u", "-m", "pipeline.uploads"]
_ONE = threading.RLock()                            # 鍵を確かめるのと始めるのが、画面からの別々の頼みで重ならないように


class Missing(SystemExit):
    """その動画は無い。"""


class Stopped(BaseException):
    """画面から止められた。"""


class Job:
    """入れた動画1本。中身は job.json で、動いている間に書くのは、動かしているプロセスだけ。"""

    def __init__(self, folder: Path):
        self.folder, self.lock = folder, threading.RLock()
        self.data = json.loads((folder / "job.json").read_text())

    def __getitem__(self, key: str):
        return self.data[key]

    def save(self, **changes) -> None:
        with self.lock:
            self.data.update(changes)
            write_json(self.folder / "job.json", self.data, indent=1)


def _folder(name: str) -> Path:
    folder = UPLOADS / name
    if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", name) or not (folder / "job.json").exists():
        raise Missing("この動画は見つかりません。消したか、まだ入れていません")
    return folder


def _grab(path: Path, wait: bool = False):
    """鍵を取る。ほかが持っていれば None（wait なら、空くまで待つ）。"""
    f = open(path, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        f.close()
        return None
    return f


def _busy(folder: Path) -> bool:
    with _ONE:
        key = _grab(folder / "lock")
        if key:
            key.close()
        return key is None


# ---- 画面からの頼み（web/devserver.py が呼ぶ） -------------------------------------
def create(name: str, stream, size: int) -> dict:
    """送られてきた動画を置き、素性を調べる。途中で切れたり読めなかったりしたら、何も残さない。"""
    kind = Path(name).suffix.lower()
    if kind not in TYPES:
        raise SystemExit("MOV か MP4 の動画を入れてください")
    UPLOADS.mkdir(exist_ok=True)
    for old in UPLOADS.glob("*/"):                  # 送っている途中で Mac やサーバーが止まったもの
        if not (old / "job.json").exists() and old.stat().st_mtime < time.time() - 86400:
            shutil.rmtree(old)
    if size > MAX_BYTES or shutil.disk_usage(UPLOADS).free < 2 * size + 10**9:
        raise SystemExit("動画が大きすぎるか、Mac の空き容量が足りません。見たいところだけに切ってから入れてください")
    folder = UPLOADS / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    folder.mkdir()
    try:
        video, left = folder / f"video{kind}", size
        with open(video, "wb") as f:
            while left and (data := stream.read(min(left, 1 << 20))):
                f.write(data)
                left -= len(data)
        info, poster = None if left else describe(video), folder / "poster.jpg"
        if info:
            with contextlib.suppress(subprocess.CalledProcessError):
                ffmpeg("-ss", f"{info['seconds'] / 2:.2f}", "-i", str(video), "-frames:v", "1", "-vf", "scale=960:-2", str(poster))
        if not poster.exists():
            raise SystemExit("動画を読めませんでした。途中で切れたか、動画ではないファイルです")
        mark = strokes.mark_of(video)
        same = max((j for j in listing() if j["mark"] == mark), key=lambda j: j["state"] == "done", default={"id": None})["id"]     # 済んだものがあれば、そちら
        write_json(folder / "job.json", {"id": folder.name, "name": name, "mark": mark, "same": same, "before": records.made_from(mark, LESSONS),
                                         "video": video.name, "info": info, "state": "ready", "running": None, "since": None, "error": None, "progress": {}}, indent=1)
    except BaseException:
        shutil.rmtree(folder)
        raise
    return look(folder.name)


def look(name: str) -> dict:
    """いまの様子。"""
    folder = _folder(name)
    with _ONE:
        busy, data = _busy(folder), Job(folder).data
    if data["running"] and not busy:
        data.update(running=None, error="途中で止まりました。もう一度始めると、済んだところは飛ばして続けます")
    return {**data, "now": time.time()}


def listing() -> list[dict]:
    """入れた動画の一覧。新しいものから。"""
    return [look(p.parent.name) for p in sorted(UPLOADS.glob("*/job.json"), reverse=True) if p.exists()]


def choices() -> dict:
    """画面の選択肢。"""
    students: dict[str, dict] = {}
    for folder in sorted(LESSONS.glob("[!.]*/")):
        seen = [r for r in records.recorded(folder.name, LESSONS) if r[1] in SPORT_OF]
        if seen:
            day, stroke, view = seen[-1]
            side = records.load(folder.name, day, stroke, view, LESSONS)["swings"][0]["metrics"][domains.get(stroke).side_key]
            students[folder.name] = {"id": folder.name, "last": day, "sport": SPORT_OF[stroke], "view": view, "hand": "right" if side == "R" else "left"}
    for job in listing():                           # まだ記録していない生徒も、次の動画で選べるように
        if "student" in job:
            students.setdefault(job["student"], {"id": job["student"], "last": job["date"], "sport": job["sport"], "view": job["view"], "hand": job["hand"]})
    numbers = [int(s[1:]) for s in students if re.fullmatch(r"s\d{1,6}", s)]
    return {"students": sorted(students.values(), key=lambda s: s["last"], reverse=True), "next": f"s{max(numbers, default=0) + 1:02d}",
            "sports": {name: {"label": s.label, "one": s.one, "unit": s.unit, "sound": s.by_sound,
                              "kinds": {k: {"label": kind.label, "domain": kind.domain, "seconds": kind.before + kind.after} for k, kind in s.kinds.items()}}
                       for name, s in SPORTS.items()},
            "themes": {v: {name: [[k, domains.get(name).metric_labels[k][0]] for k in _themes(name, v)] for s in SPORTS.values() for name in s.measurable(v)}
                       for v in VIEWS},
            "references": [{"id": k, **{f: r[f] for f in ("label", "domain", "view", "hand")}} for k, r in side_by_side.references(OUTPUT).items()],
            "ai": importlib.util.find_spec("anthropic") is not None, "max": MAX_PICKS}


def _themes(stroke: str, view: str) -> list[str]:
    return list(progress.progress_metrics(stroke, view, reconstruction.method_name(METHOD)))


def _to_find(asked: dict) -> dict:
    day, lens = date.fromisoformat(asked["date"]), asked.get("lens", LENS_MM)
    lens = lens and float(lens)                     # 望遠か、分からないときは None
    if (asked["sport"] not in SPORTS or asked["view"] not in VIEWS or asked["hand"] not in ("right", "left")
            or lens not in (LENS_MM, 2 * LENS_MM, None)):
        raise ValueError("撮り方")
    if day > date.today():
        raise SystemExit("撮った日が、今日より先になっています")
    return {"student": records.safe(asked["student"]), "date": day.isoformat(), "sport": asked["sport"], "view": asked["view"],
            "hand": asked["hand"], "lens": lens, "keen": bool(asked.get("keen"))}


def _to_build(job: Job, asked: dict) -> dict:
    picks, refs, theme = sorted(set(map(int, asked["picks"]))), dict(asked.get("references") or {}), asked.get("theme") or None
    usable = {c["no"] for c in job["strokes"] if c["clip"]}
    if not picks or len(picks) > MAX_PICKS or not usable.issuperset(picks):
        raise SystemExit(f"1つから{MAX_PICKS}までの間で選んでください")
    known = side_by_side.references(OUTPUT)
    themes = {k for stroke in SPORTS[job["sport"]].measurable(job["view"]) for k in _themes(stroke, job["view"])}
    if any(known.get(r, {}).get("domain") != stroke for stroke, r in refs.items()) or (theme and theme not in themes):
        raise ValueError("お手本かテーマ")
    return {"choice": {"picks": picks, "references": refs, "theme": theme, "ai": bool(asked.get("ai")), "about": str(asked.get("about") or "")[:300]}}


def start(name: str, step: str, asked: dict) -> dict:
    """find か build を始める。asked は画面で選んだこと。"""
    folder = _folder(name)
    with _ONE:
        key = _grab(folder / "lock")
        if not key:
            raise SystemExit("この動画は、いま解析しています")
        with key:
            job = Job(folder)
            if job["state"] not in STEPS[step]:
                raise SystemExit("ここからは始められません。画面を開き直してください")
            try:
                chosen = _to_find(asked) if step == "find" else _to_build(job, asked)
            except (KeyError, TypeError, ValueError) as e:
                raise SystemExit(f"選んだ内容を読めませんでした（{e}）") from None
            job.save(**chosen, running=step, since=time.time(), error=None, progress={})
            key.truncate(0)
            with open(folder / "log.txt", "ab") as log:
                worker = subprocess.Popen([*WORKER, str(folder), step], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                          start_new_session=True, pass_fds=[key.fileno()])      # 鍵は、ここで渡す
            key.write(str(worker.pid))
    return look(name)


def stop(name: str) -> dict:
    """動いているものを止める。クラウドを閉じるまで待ち、閉じなければ切る。"""
    folder = _folder(name)
    with _ONE:
        pid = int((folder / "lock").read_text()) if _busy(folder) and Job(folder)["running"] else None
    for sign, wait in ((signal.SIGTERM, 25), (signal.SIGKILL, 5)) if pid else ():
        with contextlib.suppress(OSError):          # ちょうど終わったところだった
            os.killpg(pid, sign)
        until = time.monotonic() + wait
        while _busy(folder) and time.monotonic() < until:
            time.sleep(0.1)
        if not _busy(folder):
            break
    return look(name)


def remove(name: str) -> None:
    """入れた動画と、そこから作ったものをすべて消す。ほかの動画から記録した打球は残る。"""
    folder = _folder(name)
    with _ONE:
        job = Job(folder)
        used = "student" in job.data                # 打球を探したことがあれば、記録に触るかもしれない
        keys = [_grab(folder / "lock"), *([_grab(UPLOADS / "build.lock")] if used else [])]
    with contextlib.ExitStack() as held:
        for key in filter(None, keys):
            held.enter_context(key)
        if not all(keys):
            raise SystemExit("解析が動いている間は消せません。終わってから、もう一度押してください")
        held.callback(shutil.rmtree, folder)        # 途中でつまずいても、入れた動画は残さない
        people.discard(folder / job["video"])
        if used:
            _unrecord(folder)
            day = LESSONS / job["student"] / job["date"]
            kept = {Path(s["source"]).parent.name for p in day.glob("*/session.json") for s in json.loads(p.read_text())["swings"]}
            for clip in (folder / "clips").glob("*.mp4"):              # 3D復元の結果。同じ動画をもう一度入れて記録したものが使っていれば残す
                made = reconstruction.folder_name(clip, digest(clip)[:8], job["lens"])
                if made not in kept:
                    shutil.rmtree(day / "recon" / made, ignore_errors=True)
                people.discard(clip)
            if job["state"] == "done":
                _pages(job, [])
                _report(job, [])
            for d in (day / "recon", day, day.parent):
                with contextlib.suppress(OSError):  # 空になったフォルダだけを消す
                    d.rmdir()


def _cut_from(folder: Path) -> Callable[[dict], bool]:
    """記録の打球が、この動画から切り出したものか。"""
    return lambda s: s.get("clip", "").startswith(f"{folder / 'clips'}{os.sep}")


def _unrecord(folder: Path) -> None:
    """この動画から切り出した打球を、記録から外す。"""
    ours = _cut_from(folder)
    for p in LESSONS.glob("*/*/*/session.json"):
        if any(map(ours, json.loads(p.read_text())["swings"])):
            records.forget(p.parent, ours)
            if not p.exists():                      # 最後の1本だった。AIの文章も、もう要らない
                shutil.rmtree(p.parent)


# ---- 時間のかかる仕事（別のプロセスで動く） ------------------------------------------
def find(job: Job) -> dict:
    """打球を見つけて切り出し、一覧で動かす小さな動画も作る。"""
    new, clips = job.folder / "clips.new", job.folder / "clips"
    shutil.rmtree(new, ignore_errors=True)
    res = strokes.cut(job.folder / job["video"], new, job["view"], job["hand"], job["lens"], job["sport"],
                      **(KEEN if job["keen"] else {}), overview=False)
    (new / "cards").mkdir()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda c: strokes.preview(new / c["clip"], c, new / "cards" / f"{c['no']:02d}.mp4"), (c for c in res["strokes"] if c["clip"])))
    _unrecord(job.folder)                           # 前の切り出しで、記録したところまで進んで止まっていたら
    shutil.rmtree(clips, ignore_errors=True)
    new.rename(clips)
    return {"state": "found", "strokes": [{k: c[k] for k in ("no", "kind", "problem", "at", "clip")} for c in res["strokes"]], "choice": None, "made": []}


def build(job: Job) -> dict:
    """選んだ打球を3Dにして記録し、比べるページとレポートを作る。"""
    want, clips = job["choice"], job.folder / "clips"
    turn = _grab(UPLOADS / "build.lock")
    if not turn:                                    # 1つずつ。クラウドの台数に限りがあり、同じ日の記録に同時に書くこともできない
        job.save(progress={"stage": "wait"})
        turn = _grab(UPLOADS / "build.lock", wait=True)
    with turn:
        numbers = {clips / c["clip"]: str(c["no"]) for c in job["strokes"] if c["no"] in want["picks"]}
        parts: dict[str, dict] = {n: {} for n in numbers.values()}
        notes: list[str] = []

        def tell(video: Path, part: str, state: str) -> None:
            with job.lock:
                parts[numbers[video]][part] = state
                job.save(progress={"stage": "cloud", "parts": parts})

        job.save(since=time.time(), progress={"stage": "cloud", "parts": parts})
        drop = {c["no"] for c in job["strokes"]} - set(want["picks"])
        records.add_clips(job["student"], job["date"], clips, METHOD, drop, MAX_PICKS, want["theme"], LESSONS,
                          redo=True, say=notes.append, tell=tell)
        job.save(progress={"stage": "pages"})
        pages = _pages(job, notes)
        if want["ai"]:
            job.save(progress={"stage": "coach"})
            for page in pages:
                _coach(page, want["about"], notes)
        job.save(progress={"stage": "report"})
        _report(job, notes)
    people.discard(job.folder / job["video"])      # 元の動画の写し。選び直しには、切り出したほうを使う
    return {"state": "done", "result": {"pages": pages, "notes": notes}, "made": sorted({*job["made"], *want["picks"]})}     # made は、3Dにした打球


def _record(job: Job, stroke: str) -> Path:
    return records.folder_of(job["student"], job["date"], stroke, job["view"], LESSONS)


def _pages(job: Job, notes: list[str]) -> list[dict]:
    """この動画の打球を並べて見るページを、打ち方ごとに作り、その一覧を返す。

    打球が抜けて古くなったページも直す。同じ日のほかの動画だけでできたページには、お手本の選び方が違うかもしれないので、触らない。
    """
    out, known, web = [], side_by_side.references(OUTPUT), PAGES / "compare"
    for stroke in SPORT_OF:                         # ほかのスポーツも見る。スポーツを選び間違えて、探し直したときのため
        folder = _record(job, stroke)
        name = f"{job['student']}-{job['date'].replace('-', '')}-{stroke.split('_')[1]}-{job['view']}"
        ses, page = (json.loads(p.read_text()) if p.exists() else None for p in (folder / "session.json", web / name / "set.json"))
        ours = bool(ses) and any(map(_cut_from(job.folder), ses["swings"]))
        if not ours:
            if page and ses and report.up_to_date(page, ses):
                continue
            shutil.rmtree(web / name, ignore_errors=True)       # 作り直しにつまずいても、抜いた打球は残さない
            if not (page and ses):
                continue
        about = known.get(job["choice"]["references"].get(stroke))
        make = lambda ref: side_by_side.build(str(folder.relative_to(LESSONS)), name, ref, store=LESSONS, web=web)
        try:
            res = make(about and side_by_side.load_reference(about))
        except side_by_side.Mismatch as e:
            notes.append(f"{e}（本人の{domains.get(stroke).one}どうしを並べました）")
            res = make(None)
        if ours:
            out.append({"name": name, "stroke": stroke, "title": res["title"], "count": len(res["mine"]["clips"]), "ref": res["ref"] and res["ref"]["label"]})
    return out


def _coach(page: dict, about: str, notes: list[str]) -> None:
    """AIレポートを書かせる。書けなくても、ほかは仕上げる。"""
    try:
        material, places = report.lesson_material("", page["name"], about, LESSONS, PAGES)
        said = lesson_coach.run(material)
        for place in places:
            write_json(place / "coach.json", said, indent=2)
    except (Exception, SystemExit) as e:
        traceback.print_exc()
        notes.append(f"{page['title']}のAIレポートは書けませんでした（{type(e).__name__} {str(e)[:160]}）")


def _report(job: Job, notes: list[str]) -> None:
    """生徒に渡すレポートを、いちばん新しい日で作り直す。"""
    if not records.recorded(job["student"], LESSONS):
        shutil.rmtree(PAGES / "lessons" / job["student"], ignore_errors=True)
        return
    newest = report.write_report(job["student"], store=LESSONS, pages=PAGES)[0]["after"]["date"]
    if newest != job["date"]:
        notes.append(f"生徒に渡すレポートは、いちばん新しい日（{newest}）の分です。この動画は、それより前の記録として残しました")


def work(job: Job, step: str) -> dict:
    """find か build を1回動かし、job.json に書く変更を返す。"""
    done, error = {}, None
    try:
        done = {"find": find, "build": build}[step](job)
    except Stopped:
        print("止めました")
    except SystemExit as e:
        error = str(e)
    except Exception as e:
        traceback.print_exc()
        error = f"うまくいきませんでした（{type(e).__name__}: {str(e)[:200]}）。もう一度始めると、済んだところは飛ばして続けます"
    return {**done, "running": None, "error": error}


def main() -> None:
    job, step = Job(Path(sys.argv[1])), sys.argv[2]

    def stopped(*_) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise Stopped
    signal.signal(signal.SIGTERM, stopped)
    os.nice(5)                                      # 待っている間も、ほかのアプリが重くならないように
    if sys.platform == "darwin":                    # 終わるまで、Mac を眠らせない
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    changes = work(job, step)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    job.save(**changes)


if __name__ == "__main__":
    main()
