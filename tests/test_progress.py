"""前回との比較: 揺れを変化と呼ばないこと、比べてはいけない組を断ること。"""
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

import domains
from analysis import progress as P
from core import skeleton as S
from core import surface
from core.body import REST
from pipeline import reconstruction, records, report
from pipeline.files import whole, write_json
from pipeline.strokes import mark_of
from tests.synth import synth_batting, synth_golf, synth_pitch, synth_serve, synth_standing, synth_stroke

#: 競技ごとの合成動作
MOTIONS = {
    "tennis_serve": lambda: synth_serve(fps=30)[0],
    "tennis_forehand": lambda: synth_stroke("forehand", fps=30)[0],
    "tennis_backhand": lambda: synth_stroke("backhand", fps=30)[0],
    "golf_swing": synth_golf,
    "baseball_pitch": lambda: synth_pitch()[0],
    "baseball_swing": lambda: synth_batting()[0],
    "opera_posture": lambda: synth_standing(np.zeros((60, 3))),
}


def _session(values, day="2026-12-01", focus=None, **over):
    base = {"student": "t", "date": day, "domain": "golf_swing", "view": "face_on",
            "method": "SAM 3D Body", "fps": 60.0, "focus": focus}
    base.update(over)
    n = len(next(iter(values.values())))
    base["swings"] = [{"metrics": {"lead_side": "L", **{k: v[i] for k, v in values.items()}}} for i in range(n)]
    return base


def _row(res, key):
    return next(r for r in res["rows"] if r["key"] == key)


def test_permutation_p_matches_hand_count():
    # 3対3で完全に分かれたとき、20通りのうち両側2通り
    assert P.permutation_p([1, 2, 3], [7, 8, 9]) == pytest.approx(0.1)
    assert P.smallest_p(3, 3) == pytest.approx(0.1)
    assert P.smallest_p(5, 5) == pytest.approx(2 / 252)


def test_three_swings_are_never_enough():
    """3本ずつでは、どれだけ離れていても「変わった」と言わない。"""
    res = P.compare(_session({"head_move_cm": [10, 11, 12]}, focus="head_move_cm"),
                    _session({"head_move_cm": [1, 2, 3]}))
    assert _row(res, "head_move_cm")["verdict"] == P.TOO_FEW


def test_clear_change_and_noise_are_told_apart():
    rng = np.random.default_rng(0)
    noise = lambda c: (c + rng.normal(0, 0.1, 6)).tolist()
    res = P.compare(_session({"head_move_cm": noise(10), "tempo_ratio": noise(3)}, focus="head_move_cm"),
                    _session({"head_move_cm": noise(7), "tempo_ratio": noise(3)}))
    assert res["rows"][0]["key"] == "head_move_cm" and res["rows"][0]["focus"]
    assert _row(res, "head_move_cm")["verdict"] == P.CHANGED
    assert _row(res, "tempo_ratio")["verdict"] == P.WITHIN


def test_focus_must_be_set_before_the_comparison():
    """今回の側に書かれたテーマは、後付けなので無視する。"""
    res = P.compare(_session({"head_move_cm": [1.0] * 5}), _session({"head_move_cm": [2.0] * 5}, focus="head_move_cm"))
    assert res["focus"] is None and not any(r["focus"] for r in res["rows"])


@pytest.mark.parametrize("over", [{"view": "down_the_line"}, {"method": "GVHMR + SAM 3D Body"}, {"fps": 30.0}])
def test_refuses_to_compare_different_conditions(over):
    v = {"head_move_cm": [1.0] * 5}
    res = P.compare(_session(v), _session(v, **over))
    assert not res["comparable"] and res["rows"] == []


def test_face_on_drops_spine_tilt():
    assert "spine_tilt_change_deg" not in P.progress_metrics("golf_swing", "face_on")
    assert "spine_tilt_change_deg" in P.progress_metrics("golf_swing", "down_the_line")


def test_a_serve_shows_only_what_the_method_can_measure():
    """SAM 3D Body だけでは、体の位置が揺れる。当てにならない数字を、生徒に渡す紙に出さないこと。"""
    m = {k: [1.0] * 5 for k in domains.get("tennis_serve").headline}
    shown = lambda method: {r["key"] for r in P.first(_session(m, domain="tennis_serve", view="side", method=method))["rows"]}
    assert shown("SAM 3D Body") == {"min_knee_deg_overall"}
    assert shown("GVHMR + SAM 3D Body") == set(m)


def test_missing_values_are_not_treated_as_zero():
    res = P.compare(_session({"tempo_ratio": [None, float("nan"), None, None, None]}), _session({"tempo_ratio": [3.0] * 5}))
    r = _row(res, "tempo_ratio")
    assert r["verdict"] == P.NO_DATA and r["diff"] is None


@pytest.mark.parametrize("missing, verdict", [(1, P.CHANGED), (2, P.NO_DATA)])
def test_a_number_missing_from_many_swings_is_not_compared(missing, verdict):
    """手が体に隠れた打球だけが抜けると、残りの平均は偏る。"""
    a, b = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5], [None] * missing + [5.0, 5.1, 5.2, 5.3, 5.4, 5.5][missing:]
    res = P.compare(_session({"head_move_cm": a}, focus="head_move_cm"), _session({"head_move_cm": b}))
    assert _row(res, "head_move_cm")["verdict"] == verdict


@pytest.mark.parametrize("turn_deg, right_is_on_the_right", [(0, False), (180, True), (40, False), (140, True)])
def test_pose_is_drawn_as_the_camera_saw_it(turn_deg, right_is_on_the_right):
    """胸を向けていれば本人の右は画像の左、背中なら右。体の向きから視点を推測しないこと。"""
    from core.skeleton import L_SHOULDER, R_SHOULDER
    J, _ = synth_serve(fps=30)                          # y が上、右手は +x、-z（カメラ）を向く
    a = np.radians(turn_deg)
    J = J @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    cam = J * np.array([-1.0, -1.0, 1.0])               # カメラ座標（上が -Y）。掌性は保つ
    drawn = [np.array(P.pose_images(j, {"start": 0})["start"]) for j in (J, cam)]
    assert np.allclose(*drawn)                          # 復元の手法が違っても同じ絵になる
    assert (drawn[0][R_SHOULDER, 0] > drawn[0][L_SHOULDER, 0]) == right_is_on_the_right
    assert drawn[0][:, 1].min() == pytest.approx(0, abs=1e-6)


def test_pose_is_refused_when_the_camera_direction_is_unknown():
    J, _ = synth_serve(fps=30)
    with pytest.raises(ValueError):
        P.pose_images(J[..., [0, 2, 1]] * np.array([1.0, -1.0, 1.0]), {"start": 0})      # z が上


@pytest.mark.parametrize("name", domains.names())
def test_every_sport_gives_the_report_what_it_needs(name):
    """向きの名前・利き側・描く局面を、書き忘れたまま競技を足せないようにする。"""
    import analysis
    d = domains.get(name)
    m = analysis.analyze(MOTIONS[name](), 30.0, name)[0]
    assert d.views and all(d.views.values())
    assert [k for k in m if k.endswith("_side")] == ([d.side_key] if d.side_key else [])
    assert d.report_phases and set(d.report_phases) <= set(m["phases"])


@pytest.mark.parametrize("name", [n for n in domains.names() if domains.get(n).side_key])
def test_a_swing_with_the_wrong_side_is_pointed_out(name):
    d = domains.get(name)
    ses = [{"domain": name, "view": next(iter(d.views)), "method": "SAM 3D Body", "fps": 60.0,
            "swings": [{"metrics": {d.side_key: "R"}} for _ in range(5)]} for _ in range(2)]
    assert P.comparable(*ses) == []
    ses[1]["swings"][1]["metrics"][d.side_key] = "L"
    ses[1]["swings"][3]["metrics"][d.side_key] = "L"
    (why,) = P.comparable(*ses)
    assert f"今回の2・4{d.unit}目" in why


def test_reasons_use_words_people_know():
    v = {"head_move_cm": [1.0] * 5}
    (why,) = P.comparable(_session(v), _session(v, view="down_the_line"))
    assert "正面" in why and "飛球線の後方" in why and "face_on" not in why


def test_the_table_lists_every_swing_and_hides_what_cannot_be_measured():
    values = {"contact_ahead_cm": [30, 40], "contact_apart_cm": [1, 2], "both_hands_pct": [100, float("nan")], "wrap_cm": [None, None]}
    rows = {r["key"]: r["mine"] for r in P.table(_session(values, domain="tennis_forehand", view="side"))}
    assert rows == {"contact_ahead_cm": [30, 40], "both_hands_pct": [100, None]}


def test_a_swing_with_missing_numbers_is_not_the_one_drawn():
    """手が隠れて測れなかった打球は腕の絵も崩れている。中央値に近くても代表にしない。"""
    v = {k: [1.0, 2.0, 3.0] for k in domains.get("golf_swing").headline}
    ses = _session({**v, "tempo_ratio": [3.0, None, 3.1]})
    assert P.representative(ses, ["head_move_cm"]) != 1
    assert P.representative(_session(v), ["head_move_cm"]) == 1


def _record(tmp_path, student, day, name, n=5, seed=0, view=None):
    rng = np.random.default_rng(seed)
    J, files = MOTIONS[name](), []
    for i in range(n):
        f = tmp_path / f"{name}_{day}_{view}_{i}" / "s3_joints.npy"
        f.parent.mkdir()
        np.save(f, J + rng.normal(0, 0.002, J.shape))
        files.append(f)
    d = domains.get(name)
    view = view or next(iter(d.views))
    records.add(student, day, view, 30.0, files, name, P.progress_metrics(name, view, "SAM 3D Body")[0], store=tmp_path / "store")


@pytest.mark.parametrize("name", domains.names())
def test_lesson_round_trip(tmp_path, name):
    """記録 → 比較 → JSON が、どの競技でも最後まで通ること。"""
    for seed, day in enumerate(("2026-12-01", "2026-12-15")):
        _record(tmp_path, "s01", day, name, seed=seed)
    (rep,) = report.build_reports("s01", store=tmp_path / "store")
    d = domains.get(name)
    assert rep["comparable"] and rep["before"]["n"] == rep["after"]["n"] == 5
    assert rep["view"] in next(iter(d.views.values())) and "（" not in rep["view"]
    assert tuple(rep["after"]["poses"]) == d.report_phases
    write_json(tmp_path / "r.json", rep)
    json.loads((tmp_path / "r.json").read_text())


@pytest.mark.parametrize("name", domains.names())
def test_the_first_lesson_gets_a_report_without_verdicts(tmp_path, name):
    """1回目は比べる相手がいない。数字と姿勢だけを出し、判定は付けないこと。"""
    _record(tmp_path, "s01", "2026-12-01", name)
    (rep,) = report.build_reports("s01", store=tmp_path / "store")
    assert rep["before"] is None and not rep["note"] and rep["after"]["n"] == 5 and rep["after"]["poses"]
    assert rep["rows"][0]["focus"] and rep["rows"][0]["key"] == rep["focus"]
    assert not any("verdict" in r or "diff" in r or r["before"] for r in rep["rows"])
    write_json(tmp_path / "r.json", rep)

    _record(tmp_path, "s01", "2026-12-15", name, seed=1)
    assert report.build_reports("s01", store=tmp_path / "store")[0]["before"]["date"] == "2026-12-01"
    assert report.build_reports("s01", after="2026-12-01", store=tmp_path / "store")[0]["before"] is None


@pytest.mark.parametrize("dates", [{}, {"after": "2026-12-02"}, {"before": "2026-12-02"},
                                   {"before": "2026-12-01", "after": "2026-12-01"}])
def test_a_day_without_a_record_is_refused(tmp_path, dates):
    if dates:
        _record(tmp_path, "s01", "2026-12-01", "tennis_serve")
    with pytest.raises(SystemExit, match="記録がありません"):
        report.build_reports("s01", store=tmp_path / "store", **dates)


@pytest.mark.parametrize("name", domains.names())
def test_whole_body_drift_does_not_move_the_compared_numbers(name):
    """SAM 3D Body は体全体の位置が10cmほど揺れる。フォームの変化に化けないこと。"""
    import analysis
    rng = np.random.default_rng(0)
    J = MOTIONS[name]()
    J = J + rng.normal(0, 0.001, J.shape)      # 合成動作は手の速さが同点の枚があり、丸めで順位が変わる
    n = len(J)
    drift = np.stack([np.interp(np.arange(n), np.linspace(0, n - 1, 6), rng.normal(0, 0.05, 6))
                      for _ in range(3)], -1)
    a, b = (analysis.analyze(x, 30.0, name)[0] for x in (J, J + drift[:, None]))
    for k in P.progress_metrics(name, None, "SAM 3D Body"):
        assert np.isfinite(a[k]) and b[k] == pytest.approx(a[k], abs=1e-6), k


def test_slow_motion_is_steadied_before_measuring(tmp_path):
    """240fps・1枚ずつ推定する手法のぶれで、接地とインパクトを取り違えないこと。"""
    slow, *_, contact, fps = synth_batting()
    k = int(240 / fps)
    t = np.arange((len(slow) - 1) * k + 1) / k
    J = np.stack([np.interp(t, np.arange(len(slow)), c) for c in slow.reshape(len(slow), -1).T], -1).reshape(-1, 24, 3)
    J = J + np.random.default_rng(0).normal(0, 0.012, J.shape)
    got = {}
    for prefix in ("s3", "gs"):
        f = tmp_path / prefix / f"{prefix}_joints.npy"
        f.parent.mkdir()
        np.save(f, J)
        ses = records.add(prefix, "2026-12-01", "side", 240.0, [f], "baseball_swing", store=tmp_path / "store")
        got[prefix] = ses["swings"][0]["metrics"]
        assert np.array_equal(np.load(tmp_path / "store" / prefix / "2026-12-01" / "baseball_swing-side" / "swing_01.npy"),
                              J)                           # 生を残す
    assert abs(got["s3"]["phases"]["contact"] - contact * k) <= k
    assert got["s3"]["phases"] != got["gs"]["phases"]          # 組み合わせるときにならしてあるほうには、手を加えない


@pytest.mark.parametrize("fps, method, same", [(30, "SAM 3D Body", True), (60, "SAM 3D Body", True),
                                               (240, "SAM 3D Body", False), (240, "GVHMR + SAM 3D Body", True)])
def test_normal_speed_footage_is_left_alone(fps, method, same):
    J = np.random.default_rng(0).normal(size=(40, 24, 3))
    assert np.array_equal(reconstruction.steady(J, fps, method), J) == same


def test_each_kind_of_stroke_is_compared_with_its_own_last_time(tmp_path):
    """1日にフォアもバックも記録する。別の打ち方や別の競技とは比べないこと。"""
    for day, name in (("2026-12-01", "golf_swing"), ("2026-12-08", "tennis_forehand"),
                      ("2026-12-15", "tennis_backhand"), ("2026-12-15", "tennis_forehand")):
        _record(tmp_path, "s01", day, name, seed=int(day[-2:]))
    fore, back = report.build_reports("s01", store=tmp_path / "store")
    assert (fore["domain_label"], back["domain_label"]) == ("テニス フォアハンド", "テニス バックハンド")
    assert fore["before"]["date"] == "2026-12-08" and back["before"] is None and not back["note"]


def test_another_camera_position_is_explained_not_compared(tmp_path):
    for day, view in (("2026-12-01", "side"), ("2026-12-08", "front"), ("2026-12-15", "side")):
        _record(tmp_path, "s01", day, "tennis_forehand", view=view, seed=int(day[-2:]))
    build = lambda **kw: report.build_reports("s01", store=tmp_path / "store", **kw)[0]
    rep = build(after="2026-12-08")
    assert rep["before"] is None and "横から" in rep["note"] and rep["view"] == "前"
    rep = build()                                       # 間に別の向きの回があっても、同じ向きの前回と比べる
    assert rep["before"]["date"] == "2026-12-01" and not rep["note"]


def test_wrong_options_stop_before_the_reconstruction(monkeypatch):
    """復元は1本に数分かかる。向きやテーマの書き間違いは、その前に止める。"""
    from tools import lesson
    monkeypatch.setattr(records, "reconstruct", lambda *a: pytest.fail("復元が始まってしまった"))
    base = ["lesson.py", "add", "--student", "s01", "--fps", "60", "--videos", "x.mp4"]
    for extra, word in ((["--view", "face_on"], "--view"),
                        (["--domain", "golf_swing", "--view", "face_on", "--method", "sam3d",
                          "--focus", "spine_tilt_change_deg"], "--focus"),
                        (["--view", "side", "--method", "sam3d", "--focus", "com_rise_m"], "SAM 3D Body")):
        monkeypatch.setattr("sys.argv", base + extra)
        with pytest.raises(SystemExit, match=word):
            lesson.main()


@pytest.fixture
def cloud(monkeypatch, tmp_path):
    """Modal の代わり。呼ばれた手法と動画を記録し、`fail` に入れた組だけ失敗する。

    SAM 3D Body は、背丈が「動画の大きさ」m の人を返す。GVHMR は、渡された骨格のまま立っている人を返す。
    """
    from contextlib import contextmanager
    from types import SimpleNamespace
    calls, given, fail = [], [], set()

    @contextmanager
    def fake(parts):
        def send(part, video, inputs):
            assert part in parts
            calls.append((part, video.name))
            given.append(inputs)
            if (part, video.name) in fail:
                raise RuntimeError("out of memory")
            size = len(video.read_bytes())
            files = {"s3_joints.npy": np.repeat(REST[None] * size, 4, 0)} if part == "sam3d" else {
                "gv_pose.npz": {"turns": np.zeros((4, 22, 3)), "root": np.zeros((4, 3)), "rest": np.array(inputs["skeleton"])}}
            out = {"extra.bin": b"v", "_missing": "0"}
            for name, a in files.items():
                np.savez(buf := io.BytesIO(), **a) if isinstance(a, dict) else np.save(buf := io.BytesIO(), a)
                out[name] = buf.getvalue()
            return out
        yield send

    monkeypatch.setattr(reconstruction, "cloud", fake)
    monkeypatch.setattr(reconstruction, "person_boxes", lambda v: np.array([[1.04, 2, 3, len(v.name)]]))
    monkeypatch.setattr(reconstruction, "body_surface", lambda folder: (np.zeros((4, 1, 3)), None))
    monkeypatch.setattr(reconstruction, "video_info", lambda v: {"width": 100, "height": 100, "seconds": 1.0, "fps": 60.0})
    monkeypatch.setattr(reconstruction, "outline", lambda surface, focal, size: np.array([[5.04, 6, 7, 8]] * 4))
    videos = [tmp_path / f"serve_{i}.mp4" for i in range(5)]
    for i, v in enumerate(videos):
        v.write_bytes(b"x" * (i + 1))
    return SimpleNamespace(calls=calls, given=given, fail=fail, videos=videos, run=lambda vs, method="sam3d", fps=60.0, lens=None:
                           reconstruction.reconstruct(vs, tmp_path / "recon", method, fps, lens))


def test_videos_go_to_the_chosen_method_and_keep_their_order(cloud):
    got = cloud.run(cloud.videos, "sam3d")
    assert sorted(cloud.calls) == [("sam3d", f"serve_{i}.mp4") for i in range(5)]
    assert cloud.given == [{"boxes": [[1.0, 2, 3, 11]], "lens_mm": None}] * 5
    assert [round(np.load(g)[0, S.PELVIS, 1] / REST[S.PELVIS, 1]) for g in got] == [1, 2, 3, 4, 5]
    assert {p.name for p in got[0].parent.iterdir()} == {"s3_joints.npy", "extra.bin"}


def test_the_second_method_gets_the_skeleton_of_the_same_person_and_they_become_one(cloud, monkeypatch):
    """GVHMR には、先に済んだ SAM 3D Body から、体をちょうど囲む枠と、本人の骨格を渡す。別の人のものと取り違えないこと。"""
    monkeypatch.setattr(reconstruction, "combine", lambda gvhmr, sam3d, fps: np.stack([gvhmr, sam3d, 0 * sam3d + fps]))
    got = cloud.run(cloud.videos[:2], "both", lens=24)
    assert [g.name for g in got] == ["gs_joints.npy"] * 2 and "24mm" in got[0].parent.name
    for i, g in enumerate(got):
        assert [p for p, name in cloud.calls if name == f"serve_{i}.mp4"] == ["sam3d", "gvhmr"]
        gvhmr, sam3d, fps = np.load(g)
        bones = lambda J: np.linalg.norm(J[:, 1:] - J[:, S.PARENTS[1:]], axis=-1)
        np.testing.assert_allclose(bones(gvhmr), bones(sam3d))
        np.testing.assert_allclose(sam3d[0], REST * (i + 1))
        assert (fps == 60).all()
    inputs = {part: [x for (p, _), x in zip(cloud.calls, cloud.given) if p == part] for part in ("sam3d", "gvhmr")}
    assert [x["boxes"] for x in inputs["sam3d"]] == [[[1.0, 2, 3, 11]]] * 2
    assert [x["boxes"] for x in inputs["gvhmr"]] == [[[5.0, 6, 7, 8]] * 4] * 2
    assert {x["lens_mm"] for x in cloud.given} == {24}
    cloud.run(cloud.videos[:2], "both", lens=24)
    assert len(cloud.calls) == 4                                        # 済んだものは送らない
    cloud.run(cloud.videos[:2], "both", lens=48)
    assert len(cloud.calls) == 8                                        # レンズが違えば、別の復元


def test_the_second_method_gets_a_box_that_fits_the_body(monkeypatch, tmp_path):
    """GVHMR は枠の大きさから距離を決める。先に済んだ SAM 3D Body の体の表面から、ぴったりの枠を作ること。"""
    monkeypatch.setattr(reconstruction, "video_info", lambda v: {"width": 1000, "height": 800})
    np.save(tmp_path / "s3_joints.npy", np.repeat(REST[None], 8, 0))
    body = np.array([[-0.4, -0.9, 0], [0.5, 0.8, 0], [0, 0, 0.1]])                      # 6m 先の、高さ 1.7m の体
    np.savez_compressed(tmp_path / "s3_surface.npz", packed=surface.pack(np.repeat((body * 1e4).round()[None], 8, 0)), faces=np.zeros((1, 3), np.uint16))
    np.save(tmp_path / "s3_cam_t.npy", np.repeat([[0.0, 0, 6]], 8, 0))
    f = np.hypot(1000, 800) / 6                                                         # 6m 先の 1m が何 px か
    room = 0.015 * 1.7 * f
    want = [500 - 0.4 * f - room, 400 - 0.9 * f - room, 500 + 0.5 * f + room, 400 + 0.8 * f + room]
    got = reconstruction.inputs_for("gvhmr", Path("x.mp4"), tmp_path, None)
    np.testing.assert_allclose(got["boxes"], [want] * 8, atol=0.1)
    np.testing.assert_allclose(got["skeleton"], REST)


def test_a_failed_video_is_the_only_one_redone(cloud, monkeypatch):
    monkeypatch.setattr(reconstruction, "combine", lambda gvhmr, sam3d, fps: sam3d)
    cloud.fail.add(("gvhmr", "serve_2.mp4"))
    with pytest.raises(SystemExit, match="serve_2.mp4"):
        cloud.run(cloud.videos, "both")
    cloud.fail.clear()
    cloud.calls.clear()
    assert len(cloud.run(cloud.videos, "both")) == 5
    assert cloud.calls == [("gvhmr", "serve_2.mp4")]                    # 済んでいる SAM 3D Body のほうは、やり直さない


def test_a_result_cut_short_never_looks_finished(cloud, monkeypatch, tmp_path):
    """「やめる」を押されると、書いている途中でも切られる。そのときに残ったものを、済んだものとして使わないこと。"""
    path = tmp_path / "a/result.npy"
    with whole(path) as part:
        np.save(part, np.zeros(3))
        assert not path.exists()                                        # 書いている間は、まだ無い
    assert [p.name for p in path.parent.iterdir()] == ["result.npy"]
    with pytest.raises(KeyboardInterrupt), whole(path) as part:
        part.write_bytes(b"half")
        raise KeyboardInterrupt
    assert len(np.load(path)) == 3 and len(list(path.parent.iterdir())) == 1        # 前のものが、そのまま残る

    placed, real = [], os.replace                                       # 復元の結果も、その書き方で置いていること
    monkeypatch.setattr(os, "replace", lambda part, to: (placed.append(Path(to).name), real(part, to)))
    monkeypatch.setattr(reconstruction, "combine", lambda gvhmr, sam3d, fps: sam3d)
    cloud.run(cloud.videos[:1], "both")
    assert placed == ["extra.bin", "s3_joints.npy", "extra.bin", "gv_pose.npz", "gs_joints.npy"]       # 「済み」の印は、いつも最後


def test_results_that_do_not_line_up_are_not_recorded(cloud, monkeypatch):

    def uneven(gvhmr, sam3d, fps):
        raise ValueError("コマ数が違います")
    monkeypatch.setattr(reconstruction, "combine", uneven)
    with pytest.raises(SystemExit, match="serve_0.mp4"):
        cloud.run(cloud.videos[:1], "both")


def test_a_serve_is_recorded_with_its_video_like_a_stroke(tmp_path, monkeypatch):
    """動画から直接記録する競技でも、ストロークと同じ形で、どの動画の動作かが残ること。"""
    videos, joints = [], []
    for i in range(2):
        videos.append(tmp_path / f"serve_{i}.mp4")
        videos[i].write_bytes(bytes([i]))
        joints.append(tmp_path / str(i) / "s3_joints.npy")
        joints[i].parent.mkdir()
        np.save(joints[i], synth_serve(fps=30)[0] + np.random.default_rng(i).normal(0, 0.001, (1, 24, 3)))
    monkeypatch.setattr(records, "reconstruct", lambda *asked: joints)
    ses = records.add_videos("s01", "2026-12-24", "side", 30, videos, "tennis_serve", "sam3d", store=tmp_path / "store")
    assert [(s["clip"], s["video"]) for s in ses["swings"]] == [(str(v), mark_of(v)) for v in videos]
    assert ses["lens_mm"] == 24 and records.made_from(mark_of(videos[1]), tmp_path / "store") == [("s01", "2026-12-24")]


@pytest.mark.parametrize("name, shot, heard", [("s3_joints.npy", 30.0, 3.41), ("gs_joints.npy", 30.0, 3.41), ("s3_joints.npy", 240.0, None)])
def test_the_hit_sound_decides_the_contact_of_a_single_serve(tmp_path, monkeypatch, name, shot, heard):
    """音が届くまでの距離は、カメラから見た位置で測る。スロー撮影の動画では、音もゆっくりなので使わない。"""
    asked, joints = [], tmp_path / name
    J = synth_serve(fps=30)[0]
    np.save(joints, J - J[:, :1] + [0, 3, 4])
    monkeypatch.setattr(records, "video_info", lambda p: {"fps": 30.0})
    monkeypatch.setattr(records, "hit_near", lambda video, at, away: asked.append((at, away)) or 3.41)
    got = records._heard(tmp_path / "serve.mp4", joints, shot, "tennis_serve")
    assert got == (heard and {"contact": heard})
    assert asked == ([(pytest.approx(3.43, abs=0.05), pytest.approx(5))] if heard else [])


def test_a_recut_video_with_the_same_name_is_not_mistaken_for_the_old_one(cloud):
    cloud.run(cloud.videos)
    cloud.videos[0].write_bytes(b"y" * 9)
    assert np.load(cloud.run(cloud.videos)[0])[0, S.PELVIS, 1] == pytest.approx(9 * REST[S.PELVIS, 1])


@pytest.mark.parametrize("info, fps, word", [({"seconds": 360.0, "fps": 60.0}, 60.0, "360 秒"),
                                             ({"seconds": 3.4, "fps": 59.94}, 30.0, "60fps")])
def test_an_uncut_or_mislabelled_video_is_refused_before_the_reconstruction(cloud, monkeypatch, info, fps, word):
    monkeypatch.setattr(reconstruction, "video_info", lambda p: info)
    with pytest.raises(SystemExit, match=word):
        cloud.run(cloud.videos, fps=fps)
    assert cloud.calls == []


def test_the_same_video_twice_is_refused_before_the_reconstruction(cloud):
    copy = cloud.videos[0].with_name("copy.mp4")
    copy.write_bytes(cloud.videos[0].read_bytes())
    with pytest.raises(SystemExit, match="同じ動画"):
        cloud.run([*cloud.videos, copy])
    assert cloud.calls == []


def test_the_same_swing_is_not_counted_twice(tmp_path):
    """同じ動作を足すとばらつきが小さく見え、「変わった」と言いすぎる。"""
    _record(tmp_path, "s01", "2026-12-01", "tennis_serve")
    again = sorted(tmp_path.glob("tennis_serve_*/s3_joints.npy"))[:1]
    with pytest.raises(SystemExit, match="記録済み"):
        records.add("s01", "2026-12-01", "side", 30.0, again, "tennis_serve", store=tmp_path / "store")
    assert len(records.load("s01", "2026-12-01", "tennis_serve", "side", tmp_path / "store")["swings"]) == 5


def test_student_name_cannot_escape_the_store(tmp_path):
    with pytest.raises(SystemExit):
        records.load("../secret", "2026-12-01", "tennis_serve", "side", tmp_path)
