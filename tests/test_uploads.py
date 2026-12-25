"""アップロードの画面の裏側: 入れた動画が、選んだ打球だけのページとレポートになり、消せば跡が残らないこと。

クラウドと、打球や投球を見つけるところ（macOS の Vision を使う）だけを代わりのものにして、ほかは本物を動かす。
"""
import io
import json
import struct
import sys
import time
import zlib
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from core import skeleton as S
from core import surface
from pipeline import people, reconstruction, records, side_by_side, strokes, uploads
from pipeline.files import digest, write_json
from pipeline.video import describe, ffmpeg
from tests.synth import filmed, filmed_pitch, filmed_serve, skin

FPS, SIZE = 30, (320, 180)
FORE, BACK, SERVE, PITCH = "forehand", "backhand", "serve", "pitch"
DOMAINS = {FORE: "tennis_forehand", BACK: "tennis_backhand", SERVE: "tennis_serve", PITCH: "baseball_pitch"}


@pytest.fixture(scope="session")
def film(tmp_path_factory):
    """1本ぶんの長さの、音の入った動画（中身）。"""
    out = tmp_path_factory.mktemp("film") / "film.mp4"
    ffmpeg("-f", "lavfi", "-i", f"testsrc=size={SIZE[0]}x{SIZE[1]}:rate={FPS}:duration=1.9", "-f", "lavfi", "-i", "sine=duration=1.9",
           "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-metadata", "creation_time=2026-12-01T03:00:00Z", str(out))
    return out.read_bytes()


#: 画面で選ぶ撮り方
HOW = {"student": "s09", "date": "2026-12-01", "sport": "tennis", "view": "side", "hand": "right"}


def another(film: bytes, n: int) -> bytes:
    """見た目は同じで、中身の印だけが違う動画。"""
    return film + struct.pack(">I4sI", 12, b"free", n)


def cloud_result(kind: str, n: int, camera: str | None = None, hand: str = "right") -> dict:
    """クラウドが返すもの。2つの手法の分をまとめて。GVHMR の分は、角度の代わりに、関節の位置をそのまま入れる。"""
    if kind == PITCH:
        J = filmed_pitch(hand, camera or "side", fps=FPS)[0][30:87]                 # 足を上げたところから、投げ終わりまで
    else:
        J = filmed_serve(FPS) if kind == "overhead" else filmed(kind=kind, camera=camera or "side_right", hand=hand, fps=FPS)[0]
    J = J + np.random.default_rng(n).normal(0, 0.002, J.shape)
    at = J[:, 0]
    body = {"packed": surface.pack(((skin(J) - at[:, None]) * 1e4).round()), "faces": np.zeros((4, 3), np.uint16)}
    return {"sam3d": {"s3_joints.npy": J, "s3_surface.npz": body, "s3_cam_t.npy": at, "s3_boxes.npy": np.array([[0, 0, *SIZE]] * len(J), float)},
            "gvhmr": {"gv_pose.npz": {"joints": J}}}


@pytest.fixture
def desk(film, monkeypatch, tmp_path):
    """一時フォルダの中だけで動く、画面の裏側。"""
    sent, broken = [], set()
    where = {"UPLOADS": tmp_path / "uploads", "LESSONS": tmp_path / "lessons", "PAGES": tmp_path / "pages", "OUTPUT": tmp_path / "output"}
    for name, path in where.items():
        monkeypatch.setattr(uploads, name, path)
    monkeypatch.setattr(people.Path, "home", lambda: tmp_path / "home")

    def cut(video, out, view, hand, lens, sport, **keen):
        """本物の `strokes.cut` の代わり。動画の名前（中身ではない）に、入っている打球が書いてある。"""
        out.mkdir(parents=True)
        mark = strokes.mark_of(video)
        rows = []
        for n, kind in enumerate(json.loads((out.parent / "job.json").read_text())["name"].split(".")[0].split("_"), 1):
            clip = None if kind == "lost" else f"{n:02d}_{kind}.mp4"
            if clip:
                (out / clip).write_bytes(another(film, int(mark[:6], 16) + n))
            rows.append({"no": n, "kind": None if kind == "lost" else kind, "problem": None if clip else "画面の端で切れている", "at": 2.0 * n,
                         "at_in_clip": 1.67 if kind == PITCH else 1.21, "where": [0.5, 0.5], "clip": clip, "window": clip and [0.2, 0, 0.5625, 1]})
        res = {"video": video.name, "mark": mark, "sport": sport, "view": view, "hand": hand, "fps": FPS, "lens_mm": lens, "strokes": rows}
        write_json(out / "strokes.json", res)
        return res

    @contextmanager
    def cloud(parts):
        def send(part, video, inputs):
            sent.append((video.stem, part))
            assert ("skeleton" in inputs) == (part == "gvhmr") and inputs["boxes"]
            if video.stem in broken:
                raise ConnectionError("切れた")
            about = json.loads(video.with_name("about.json").read_text()) if video.with_name("about.json").exists() else {}
            kind = about.pop("kind", None) or video.stem.split("_")[1]
            out = {}
            for name, a in cloud_result(kind, int(digest(video)[:6], 16), **about)[part].items():
                buf = io.BytesIO()
                np.savez_compressed(buf, **a) if isinstance(a, dict) else np.save(buf, a)
                out[name] = buf.getvalue()
            return out
        yield send

    monkeypatch.setattr(strokes, "cut", cut)
    monkeypatch.setattr(reconstruction, "cloud", cloud)
    monkeypatch.setattr(reconstruction, "place", lambda joints: joints)
    monkeypatch.setattr(reconstruction, "person_boxes", lambda v: np.zeros((1, 4)))

    def put(name, n=0):
        data = another(film, n)
        return uploads.create(name, io.BytesIO(data), len(data))["id"]

    def run(job_id, step, **asked):
        """画面から頼んで終わるまで。別のプロセスにせず、ここで動かす。"""
        job = uploads.Job(uploads.UPLOADS / job_id)
        assert job["state"] in uploads.STEPS[step]
        chosen = uploads._to_find(asked) if step == "find" else uploads._to_build(job, asked)
        job.save(**chosen, running=step, since=time.time(), error=None, progress={})
        job.save(**uploads.work(job, step))
        return uploads.look(job_id)

    def whole(name, n=0, picks=None, date="2026-12-01", how=None, **asked):
        """動画を入れて、見つけて、選んで、できるまで。how は、撮り方のうち `HOW` と違うところ。"""
        job_id = put(name, n)
        found = run(job_id, "find", **{**HOW, "date": date, **(how or {})})
        return run(job_id, "build", picks=picks or [c["no"] for c in found["strokes"] if c["clip"]], **asked)

    swings = lambda kind, date="2026-12-01": records.load("s09", date, DOMAINS[kind], "side", uploads.LESSONS)["swings"]
    page = lambda kind, date="20261201": json.loads((uploads.PAGES / f"compare/s09-{date}-{kind}-side/set.json").read_text())
    return SimpleNamespace(put=put, run=run, whole=whole, sent=sent, broken=broken, swings=swings, page=page, root=tmp_path)


# -- 入れる ---------------------------------------------------------------------
def test_a_video_is_kept_only_if_it_can_be_read(desk, film):
    job = uploads.look(desk.put("rally.MOV"))
    assert (job["state"], job["info"]["sound"], job["info"]["taken"], round(job["info"]["fps"])) == ("ready", True, "2026-12-01", 30)
    assert (uploads.UPLOADS / job["id"] / "poster.jpg").exists()
    for name, data, size in (("a.mp4", film, len(film) + 1), ("a.mp4", b"text" * 99, 396), ("a.mp4", b"", 0), ("a.txt", film, len(film)),
                             ("a.mp4", film[:2000], 2000), ("", film, len(film))):
        with pytest.raises(SystemExit):
            uploads.create(name, io.BytesIO(data), size)
    assert [p.name for p in uploads.UPLOADS.iterdir()] == [job["id"]]              # 断った動画は、何も残さない


@pytest.mark.parametrize("name", ["../lessons", "20261201-120000-ffff", "", "x" * 200])
def test_only_known_videos_can_be_named(desk, name):
    for ask in (uploads.look, uploads.stop, uploads.remove, lambda n: uploads.start(n, "find", {})):
        with pytest.raises(uploads.Missing):
            ask(name)


# -- 見つけて、選んで、できるまで ------------------------------------------------------
def test_the_chosen_strokes_become_pages_and_a_report(desk):
    job_id = desk.put("forehand_forehand_backhand_lost_overhead.mov")
    job = desk.run(job_id, "find", **HOW)
    assert job["state"] == "found" and [c["kind"] for c in job["strokes"]] == [FORE, FORE, BACK, None, "overhead"]
    assert not desk.sent                                                            # 選ぶまでは、どこにも送らない
    assert describe(uploads.UPLOADS / job_id / "clips/cards/01.mp4")["width"] == 240

    themes = uploads.choices()["themes"]
    assert set(themes["side"]) == set(DOMAINS.values()) and "tennis_serve" not in themes["front"]
    theme = themes["side"]["tennis_forehand"][1][0]
    job = desk.run(job_id, "build", picks=[1, 3, 5], theme=theme)
    assert job["state"] == "done" and job["error"] is None and job["result"]["notes"] == []
    assert {s for s, _ in desk.sent} == {"01_forehand", "03_backhand", "05_overhead"}      # 選ばなかった打球は、送らない
    assert job["progress"]["stage"] == "report"
    assert [(p["title"], p["count"], p["ref"]) for p in job["result"]["pages"]] == [(f"テニス {t}", 1, None) for t in ("フォアハンド", "バックハンド", "サーブ")]
    assert desk.page(FORE)["ref"] is None and "ref" not in desk.page(FORE)["rows"][0]
    reports = json.loads((uploads.PAGES / "lessons/s09/report.json").read_text())["reports"]
    assert {r["domain_label"]: (r["after"]["n"], r["focus"]) for r in reports} == {
        "テニス フォアハンド": (1, theme), "テニス バックハンド": (1, theme), "テニス サーブ": (1, None)}      # サーブに無い指標は、サーブのテーマにしない
    assert not (uploads.UPLOADS / job_id / "video.mov").exists()                    # 元の動画の写しは、もう要らない
    assert uploads.choices()["students"] == [{"id": "s09", "last": "2026-12-01", "sport": "tennis", "view": "side", "hand": "right"}]
    assert uploads.choices()["next"] == "s10"


def test_a_serve_is_shown_with_its_own_scenes_and_more_room_above(desk):
    desk.whole("overhead_forehand.mov")
    serve, fore = desk.page(SERVE), desk.page(FORE)
    assert [p["key"] for p in serve["phases"]] == ["loading", "contact"] and [p["key"] for p in fore["phases"]] == ["takeback", "contact", "finish"]
    assert serve["scene"]["above"] > 3 > fore["scene"]["above"] and serve["gap"] is None
    assert desk.swings(SERVE)[0]["known"] == {"contact": 1.21}


def test_a_pitch_goes_the_same_way_as_a_stroke(desk):
    job = desk.whole("pitch_pitch.mov", how={"sport": "pitching", "lens": None})
    assert job["state"] == "done" and job["error"] is None and job["result"]["notes"] == []
    assert [(p["title"], p["count"]) for p in job["result"]["pages"]] == [("野球 投球", 2)]
    page = desk.page(PITCH)
    assert (page["one"], page["unit"], page["key"], page["gap"]) == ("投球", "球", "release", None)
    assert [p["key"] for p in page["phases"]] == ["lift", "foot_contact", "release"] and [c["label"] for c in page["mine"]["clips"]] == ["1球目", "2球目"]
    assert page["scene"]["follow"] is False and page["scene"]["body_w"] == 2 * side_by_side.VIDEO_HALF       # 投げ始めから投げ終わりまでを、1つの枠に入れる
    assert [w[0] for w in page["viewpoints"]] == ["横", "捕手側", "後ろ", "上"] and page["viewpoints"][1][1] == [1, 0, 0]
    assert page["mine"]["clips"][0]["floor"][1] == pytest.approx(-0.12, abs=0.02)      # 捕手のいる右へ、下がっている
    assert not any("known" in s for s in desk.swings(PITCH))                           # リリースは、3Dの動きから決める
    (report,) = json.loads((uploads.PAGES / "lessons/s09/report.json").read_text())["reports"]
    assert (report["domain_label"], report["unit"], report["after"]["n"]) == ("野球 投球", "球", 2)
    options = uploads.choices()
    assert options["students"][0]["sport"] == "pitching" and set(options["themes"]["front"]) == {"tennis_forehand", "tennis_backhand", "baseball_pitch"}
    assert {k: (s["one"], s["unit"], s["sound"]) for k, s in options["sports"].items()} == {"tennis": ("打球", "本", True), "pitching": ("投球", "球", False)}


def test_a_pitch_seen_from_the_other_side_is_turned_together_with_the_mound(desk, film):
    """背中が見える側から撮ったお手本を回すとき、床の傾きも一緒に回すこと。片方だけだと、足が床に埋まる。"""
    ref = _reference(desk, film, "pro", domain="baseball_pitch", kind=PITCH, camera="back")
    job = desk.whole("pitch.mov", how={"sport": "pitching", "lens": None}, references={"baseball_pitch": ref})
    page, folder = desk.page(PITCH), uploads.PAGES / "compare/s09-20261201-pitch-side"
    (mine,), (pro,) = page["mine"]["clips"], page["ref"]["clips"]
    assert job["result"]["notes"] == [] and pro["turned"] and "turned" not in mine
    np.testing.assert_allclose(pro["floor"], mine["floor"], atol=0.02)
    J, K = (np.array(json.loads((folder / f"{name}.json").read_text())["joints"]) for name in ("mine_1", "ref"))
    np.testing.assert_allclose(K[::8], J[::8], atol=0.06)                             # 同じ1球なので、回せば重なる


def test_a_pitcher_with_the_other_hand_is_not_mixed_in(desk, film):
    ref, how = _reference(desk, film, "pro", domain="baseball_pitch", kind=PITCH, hand="left"), {"sport": "pitching", "lens": None}
    job = desk.whole("pitch.mov", how=how, references={"baseball_pitch": ref})
    assert job["state"] == "done" and "投球どうしを並べました" in job["result"]["notes"][0] and desk.page(PITCH)["ref"] is None
    job = desk.whole("pitch.mov", n=1, how={**how, "hand": "left", "student": "s08"})
    assert job["state"] == "found" and "どれも記録できませんでした" in job["error"]        # 右投げの動画を、左投げとして記録しない


def test_choosing_the_wrong_sport_can_be_put_right(desk, monkeypatch):
    """記録したあとでつまずいた動画を、別のスポーツとして探し直すと、前のスポーツの記録とページは残らない。"""
    def fail(*a, **k):
        raise ConnectionError("ここでつまずく")
    with monkeypatch.context() as m:
        m.setattr(uploads, "_report", fail)
        job = desk.whole("forehand.mov")
    assert job["state"] == "found" and job["error"] and len(desk.swings(FORE)) == 1 and desk.page(FORE)
    clip = "pitch.mov"
    folder = uploads.UPLOADS / job["id"]
    write_json(folder / "job.json", {**json.loads((folder / "job.json").read_text()), "name": clip})        # 代わりの finder は、名前を見て中身を決める
    desk.run(job["id"], "find", **{**HOW, "sport": "pitching"})
    job = desk.run(job["id"], "build", picks=[1])
    assert job["state"] == "done" and [r[1] for r in records.recorded("s09", uploads.LESSONS)] == ["baseball_pitch"]
    assert [p.name for p in (uploads.PAGES / "compare").iterdir()] == ["s09-20261201-pitch-side"]


def test_the_page_gets_the_surface_around_the_joints(desk):
    """画面が読む体の表面を、画面と同じ手順（web/surface.js の unpack）で戻すと、同じコマの関節を包んでいること。"""
    desk.whole("forehand.mov")
    page = uploads.PAGES / "compare/s09-20261201-forehand-side"
    J = np.array(json.loads((page / "mine_1.json").read_text())["joints"])
    n = (page / "arm.bin").stat().st_size
    V = surface.unpack(np.frombuffer(zlib.decompress((page / "mine_1.bin").read_bytes()), np.uint8).reshape(2, len(J), 3, n)) / 1e4
    np.testing.assert_allclose(V.reshape(len(J), -1, 32, 3).mean(2), [[(j[a] + j[b]) / 2 for a, b in surface.BONES] for j in J], atol=0.03)


def test_a_recut_stroke_is_not_shown_with_the_3d_of_the_old_one(desk):
    desk.whole("forehand.mov")
    clip = next((uploads.UPLOADS).glob("*/clips/*.mp4"))
    clip.write_bytes(another(clip.read_bytes(), 5))
    with pytest.raises(SystemExit, match="復元したときと違います"):
        side_by_side.build("s09/2026-12-01/tennis_forehand-side", "x", store=uploads.LESSONS, web=uploads.PAGES / "compare")


def test_choosing_again_replaces_only_what_came_from_the_same_video(desk):
    first = desk.whole("forehand_forehand_backhand.mov")
    other = desk.whole("forehand_forehand.mov", n=1)
    assert len(desk.swings(FORE)) == 4 and len(desk.page(FORE)["mine"]["clips"]) == 4       # 同じ日の2本目は、続きに加わる
    assert other["result"]["pages"][0]["count"] == 4 and len(other["result"]["pages"]) == 1
    n = len(desk.sent)
    again = desk.run(first["id"], "build", picks=[2])
    assert len(desk.sent) == n                                                      # 復元は、やり直さない
    assert first["made"] == again["made"] == [1, 2, 3] and other["made"] == [1, 2]     # 外した打球も、3Dは残っている。すぐ済むことを、画面が先に言える
    assert len(desk.swings(FORE)) == 3 and [p["title"] for p in again["result"]["pages"]] == ["テニス フォアハンド"]
    assert not (uploads.PAGES / "compare/s09-20261201-backhand-side").exists()       # 選ばれなくなったバックは、残らない
    assert [r[1] for r in records.recorded("s09", uploads.LESSONS)] == ["tennis_forehand"]


def test_the_same_video_twice_is_pointed_out_and_not_counted_twice(desk):
    first = desk.whole("forehand_forehand.mov")
    second = uploads.look(desk.put("forehand_forehand.mov"))
    assert second["same"] == first["id"] and second["before"] == [["s09", "2026-12-01"]]
    assert uploads.look(desk.put("forehand_forehand.mov"))["same"] == first["id"]        # まだ済んでいない2本目より、済んだほうを案内する
    desk.run(second["id"], "find", **HOW)
    assert desk.run(second["id"], "build", picks=[1, 2])["error"] is None and len(desk.swings(FORE)) == 2
    uploads.remove(first["id"])                                                     # 入れ替わったあとなので、記録は減らない
    assert len(desk.swings(FORE)) == 2
    assert desk.run(second["id"], "build", picks=[1])["error"] is None and len(desk.swings(FORE)) == 1


def test_one_lost_connection_is_picked_up_from_where_it_stopped(desk):
    job_id = desk.put("forehand_forehand.mov")
    desk.run(job_id, "find", **HOW)
    desk.broken.add("02_forehand")
    job = desk.run(job_id, "build", picks=[1, 2])
    assert job["state"] == "found" and "1本の復元に失敗" in job["error"]
    assert job["progress"]["parts"] == {"1": {"sam3d": "done", "gvhmr": "done"}, "2": {"sam3d": "failed"}}
    assert not records.recorded("s09", uploads.LESSONS)
    desk.broken.clear()
    desk.sent.clear()
    assert desk.run(job_id, "build", picks=[1, 2])["state"] == "done"
    assert {s for s, _ in desk.sent} == {"02_forehand"}


def test_another_way_of_filming_is_refused_before_anything_is_sent(desk):
    desk.whole("forehand.mov")
    desk.sent.clear()
    job_id = desk.put("forehand.mov", n=1)
    desk.run(job_id, "find", **HOW, lens=48)
    job = desk.run(job_id, "build", picks=[1])
    assert job["state"] == "found" and "撮り方が違う" in job["error"] and not desk.sent


@pytest.mark.parametrize("asked", [{"picks": []}, {"picks": [4]}, {"picks": [99]}, {"picks": [1], "theme": "nothing"},
                                   {"picks": [1], "theme": "contact_apart_cm"}, {"picks": [1], "references": {"tennis_forehand": "nobody"}}, {}, {"picks": "x"}])
def test_what_cannot_be_analysed_cannot_be_asked_for(desk, asked):
    job_id = desk.put("forehand_forehand_backhand_lost_overhead.mov")
    with pytest.raises(SystemExit, match="ここからは始められません"):                      # まだ打球を探していない
        uploads.start(job_id, "build", asked)
    desk.run(job_id, "find", **HOW)
    with pytest.raises(SystemExit):
        uploads.start(job_id, "build", asked)
    assert uploads.look(job_id)["running"] is None


@pytest.mark.parametrize("wrong", [{"student": "../x"}, {"student": ""}, {"date": "2999-01-01"}, {"date": "きのう"}, {"view": "top"}, {"hand": "both"},
                                   {"lens": 13}, {"lens": 0}, {"sport": "soccer"}])
def test_a_wrong_way_of_filming_is_refused(desk, wrong):
    job_id = desk.put("forehand.mov")
    with pytest.raises(SystemExit):
        uploads.start(job_id, "find", {**HOW, **wrong})
    assert uploads.look(job_id)["state"] == "ready"


# -- お手本 ----------------------------------------------------------------------
def _reference(desk, film, name, domain="tennis_forehand", **about):
    """一度並べたことのあるお手本。"""
    folder = uploads.OUTPUT / name
    folder.mkdir(parents=True)
    (folder / "one.mp4").write_bytes(another(film, 77))
    (folder / "about.json").write_text(json.dumps({"kind": FORE, **about}))
    side_by_side._remember(side_by_side.Reference(folder / "one.mp4", 1.67 if "pitch" in domain else 1.21, name), domain, "side", "R")
    return f"{name}-one"


def test_a_reference_shown_once_can_be_chosen_again(desk, film):
    ref = _reference(desk, film, "pro")
    assert uploads.choices()["references"] == [{"id": ref, "label": "pro", "domain": "tennis_forehand", "view": "side", "hand": "R"}]
    job = desk.whole("forehand_backhand.mov", references={"tennis_forehand": ref})
    assert [p["ref"] for p in job["result"]["pages"]] == ["pro", None]
    assert desk.page(FORE)["ref"]["label"] == "pro" and "ref" in desk.page(FORE)["rows"][0]
    assert "pro" not in (uploads.PAGES / "lessons/s09/report.json").read_text()       # 生徒に渡すレポートには、載せない
    # 同じ日の2本目がバックだけなら、フォアのページのお手本は、そのまま
    desk.whole("backhand.mov", n=1)
    assert desk.page(FORE)["ref"]["label"] == "pro" and len(desk.page(BACK)["mine"]["clips"]) == 2
    with pytest.raises(SystemExit):                                                   # フォアのお手本を、バックには並べられない
        uploads.start(job["id"], "build", {"picks": [2], "references": {"tennis_backhand": ref}})


def test_a_reference_filmed_from_the_other_side_is_turned_to_face_the_same_way(desk, film):
    """3Dだけを回し、映像は撮ったまま出すこと。鏡には映さない（打つ手が変わってしまう）。"""
    ref = _reference(desk, film, "pro", camera="side_left")
    job = desk.whole("forehand.mov", references={"tennis_forehand": ref})
    page, folder = desk.page(FORE), uploads.PAGES / "compare/s09-20261201-forehand-side"
    assert job["result"]["notes"] == [] and page["ref"]["clips"][0]["turned"] and "turned" not in page["mine"]["clips"][0]
    mine, pro = (json.loads((folder / f"{name}.json").read_text()) for name in ("mine_1", "ref"))
    c = mine["phases"]["contact"]
    J, K = (np.array(x["joints"])[c] for x in (mine, pro))
    np.testing.assert_allclose(K, J, atol=0.05)                                       # 同じ動きなので、回せば重なる
    x = [np.array(d["on_video"])[c][[S.R_WRIST, S.PELVIS], 0] for d in (mine, pro)]
    assert x[0][0] > x[0][1] and x[1][0] < x[1][1]                                    # 映像の中では、逆を向いたまま
    n = (folder / "arm.bin").stat().st_size
    V = surface.unpack(np.frombuffer(zlib.decompress((folder / "ref.bin").read_bytes()), np.uint8).reshape(2, -1, 3, n)) / 1e4
    middle = V[c].reshape(-1, 32, 3).mean(1)
    np.testing.assert_allclose(middle, [(K[a] + K[b]) / 2 for a, b in surface.BONES], atol=0.03)


def test_a_reference_with_the_other_hand_is_left_out_with_a_note(desk, film):
    ref = _reference(desk, film, "pro", hand="left")
    job = desk.whole("forehand.mov", references={"tennis_forehand": ref})
    assert job["state"] == "done" and "お手本の利き手" in job["result"]["notes"][0] and desk.page(FORE)["ref"] is None


# -- AIレポート -------------------------------------------------------------------
def test_the_pages_are_finished_even_if_the_ai_fails(desk, monkeypatch):
    def fail(material):
        raise ConnectionError("つながらない")
    monkeypatch.setattr(uploads.lesson_coach, "run", fail)
    job = desk.whole("forehand.mov", ai=True, about="初級者")
    assert job["state"] == "done" and "AIレポートは書けませんでした" in job["result"]["notes"][0]


def test_the_ai_is_given_what_the_coach_wrote(desk, monkeypatch):
    seen = []
    monkeypatch.setattr(uploads.lesson_coach, "run", lambda m: seen.append(m) or pytest.fail("ここまで"))
    desk.whole("forehand.mov", about="書いたが、頼んでいない")
    assert not seen


# -- 消す -----------------------------------------------------------------------
def test_removing_a_video_leaves_the_others_and_no_trace_of_itself(desk):
    first = desk.whole("forehand_forehand_backhand.mov")
    other = desk.whole("forehand.mov", n=1)
    uploads.remove(first["id"])
    assert len(desk.swings(FORE)) == 1 and len(desk.page(FORE)["mine"]["clips"]) == 1
    assert not (uploads.PAGES / "compare/s09-20261201-backhand-side").exists()
    assert len(list((uploads.LESSONS / "s09/2026-12-01/recon").iterdir())) == 1
    uploads.remove(other["id"])
    left = [p for d in ("uploads", "lessons", "pages", "home") for p in (desk.root / d).rglob("*") if p.is_file() and p.name != "build.lock"]
    assert left == [] and not (uploads.LESSONS / "s09").exists() and uploads.listing() == []


def test_a_video_that_was_never_recorded_can_be_removed_while_another_is_analysed(desk):
    ready, found = desk.put("forehand.mov"), desk.put("backhand.mov", n=1)
    desk.run(found, "find", **HOW)
    with uploads._grab(uploads.UPLOADS / "build.lock"):                              # ほかの動画を解析している
        uploads.remove(ready)
        with pytest.raises(SystemExit, match="解析が動いている間"):
            uploads.remove(found)
    uploads.remove(found)
    assert uploads.listing() == []


# -- 別のプロセス --------------------------------------------------------------------
SLEEP = "from pipeline import uploads; uploads.find = lambda job: __import__('time').sleep(60); uploads.main()"


@pytest.mark.parametrize("worker, error", [(SLEEP, None), ("import time; time.sleep(60)", "途中で止まりました")])
def test_a_running_job_is_seen_and_can_be_stopped(desk, monkeypatch, worker, error):
    """止めたと分かって終わるものも、いきなり切られたものも、続きから始められること。"""
    monkeypatch.setattr(uploads, "WORKER", [sys.executable, "-c", worker])
    job_id = desk.put("forehand.mov")
    assert uploads.start(job_id, "find", HOW)["running"] == "find"
    with pytest.raises(SystemExit, match="いま解析しています"):
        uploads.start(job_id, "find", HOW)
    with pytest.raises(SystemExit, match="解析が動いている間"):
        uploads.remove(job_id)
    time.sleep(1.5 if worker is SLEEP else 0)                                         # 止める合図を受け取れるようになるまで
    begun = time.monotonic()
    job = uploads.stop(job_id)
    assert time.monotonic() - begun < 5 and job["running"] is None and job["state"] == "ready"
    assert job["error"] is None if error is None else error in job["error"]
    assert uploads.start(job_id, "find", HOW)["running"] == "find"
    uploads.stop(job_id)


def test_a_finished_job_reports_what_went_wrong(desk, monkeypatch):
    """本物の入口から動かす。Vision の代わりに、すぐ断るものを入れる。"""
    fail = "import sys; from pipeline import strokes, uploads\ndef no(*a, **k): raise SystemExit('打球が見つかりませんでした')\nstrokes.cut = no; uploads.main()"
    monkeypatch.setattr(uploads, "WORKER", [sys.executable, "-c", fail])
    job_id = desk.put("forehand.mov")
    uploads.start(job_id, "find", HOW)
    until = time.monotonic() + 20
    while uploads.look(job_id)["running"] and time.monotonic() < until:
        time.sleep(0.1)
    job = uploads.look(job_id)
    assert (job["state"], job["running"], job["error"]) == ("ready", None, "打球が見つかりませんでした")
