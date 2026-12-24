"""前回との比較: 揺れを変化と呼ばないこと、比べてはいけない組を断ること。"""
import json

import numpy as np
import pytest

import domains
from analysis import progress as P
from tests.synth import synth_serve
from tests.test_serve_analysis import _golf_swing, _pitch, _standing, _swing

#: 競技ごとの合成動作
MOTIONS = {
    "tennis_serve": lambda: synth_serve(fps=30)[0],
    "golf_swing": _golf_swing,
    "baseball_pitch": lambda: _pitch()[0],
    "baseball_swing": lambda: _swing()[0],
    "opera_posture": lambda: _standing(np.zeros((60, 3))),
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


@pytest.mark.parametrize("over", [{"view": "down_the_line"}, {"method": "GVHMR"}, {"fps": 30.0}])
def test_refuses_to_compare_different_conditions(over):
    v = {"head_move_cm": [1.0] * 5}
    res = P.compare(_session(v), _session(v, **over))
    assert not res["comparable"] and res["rows"] == []


def test_face_on_drops_spine_tilt():
    assert "spine_tilt_change_deg" not in P.progress_metrics("golf_swing", "face_on")
    assert "spine_tilt_change_deg" in P.progress_metrics("golf_swing", "down_the_line")


def test_missing_values_are_not_treated_as_zero():
    res = P.compare(_session({"tempo_ratio": [None, float("nan"), None, None, None]}), _session({"tempo_ratio": [3.0] * 5}))
    r = _row(res, "tempo_ratio")
    assert r["verdict"] == P.NO_DATA and r["diff"] is None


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
    m = analysis.analyze_json(MOTIONS[name](), 30.0, name)["metrics"]
    assert d.views and all(d.views.values())
    assert [k for k in m if k.endswith("_side")] == ([d.side_key] if d.side_key else [])
    assert d.report_phases and set(d.report_phases) <= set(m["phases"])


@pytest.mark.parametrize("name", [n for n in domains.names() if domains.get(n).side_key])
def test_a_swing_with_the_wrong_side_is_pointed_out(name):
    d = domains.get(name)
    ses = [{"domain": name, "view": next(iter(d.views)), "method": "GVHMR", "fps": 60.0,
            "swings": [{"metrics": {d.side_key: "R"}} for _ in range(5)]} for _ in range(2)]
    assert P.comparable(*ses) == []
    ses[1]["swings"][1]["metrics"][d.side_key] = "L"
    ses[1]["swings"][3]["metrics"][d.side_key] = "L"
    (why,) = P.comparable(*ses)
    assert "今回の2・4本目" in why


def test_reasons_use_words_people_know():
    v = {"head_move_cm": [1.0] * 5}
    (why,) = P.comparable(_session(v), _session(v, view="down_the_line"))
    assert "正面" in why and "飛球線の後方" in why and "face_on" not in why


def _record(tmp_path, student, day, name, n=5, seed=0):
    from tools import lesson
    rng = np.random.default_rng(seed)
    J, files = MOTIONS[name](), []
    for i in range(n):
        f = tmp_path / f"{name}_{day}_{i}" / "s3_joints.npy"
        f.parent.mkdir()
        np.save(f, J + rng.normal(0, 0.002, J.shape))
        files.append(f)
    d = domains.get(name)
    view = next(iter(d.views))
    lesson.add(student, day, view, 30.0, files, name, P.progress_metrics(name, view)[0], store=tmp_path / "store")


@pytest.mark.parametrize("name", domains.names())
def test_lesson_round_trip(tmp_path, name):
    """記録 → 比較 → JSON が、どの競技でも最後まで通ること。"""
    from tools import lesson
    for seed, day in enumerate(("2026-12-01", "2026-12-15")):
        _record(tmp_path, "s01", day, name, seed=seed)
    rep = lesson.build_report("s01", store=tmp_path / "store")
    d = domains.get(name)
    assert rep["comparable"] and rep["before"]["n"] == rep["after"]["n"] == 5
    assert rep["view"] in next(iter(d.views.values())) and "（" not in rep["view"]
    assert tuple(rep["after"]["poses"]) == d.report_phases
    lesson._dump(tmp_path / "r.json", rep)
    json.loads((tmp_path / "r.json").read_text())


@pytest.mark.parametrize("name", ["golf_swing", "opera_posture"])
def test_whole_body_drift_does_not_move_the_compared_numbers(name):
    """SAM 3D Body は体全体の位置が10cmほど揺れる。フォームの変化に化けないこと。

    打撃とテニスは一部の指標が動く（issue 021）。直したらここに足す。
    """
    import analysis
    rng = np.random.default_rng(0)
    J = MOTIONS[name]()
    J = J + rng.normal(0, 0.001, J.shape)      # 合成動作は手の速さが同点の枚があり、丸めで順位が変わる
    n = len(J)
    drift = np.stack([np.interp(np.arange(n), np.linspace(0, n - 1, 6), rng.normal(0, 0.05, 6))
                      for _ in range(3)], -1)
    a, b = (analysis.analyze_json(x, 30.0, name)["metrics"] for x in (J, J + drift[:, None]))
    assert a["phases"] == b["phases"]
    for k in P.progress_metrics(name, None):
        assert np.isfinite(a[k]) and b[k] == pytest.approx(a[k], abs=1e-6), k


def test_slow_motion_is_steadied_before_measuring(tmp_path):
    """240fps・1枚ずつ推定する手法のぶれで、接地とインパクトを取り違えないこと。"""
    from tools import lesson
    slow, *_, contact, fps = _swing()
    k = int(240 / fps)
    t = np.arange((len(slow) - 1) * k + 1) / k
    J = np.stack([np.interp(t, np.arange(len(slow)), c) for c in slow.reshape(len(slow), -1).T], -1).reshape(-1, 24, 3)
    J = J + np.random.default_rng(0).normal(0, 0.012, J.shape)
    got = {}
    for prefix in ("s3", "gv"):
        f = tmp_path / prefix / f"{prefix}_joints.npy"
        f.parent.mkdir()
        np.save(f, J)
        ses = lesson.add(prefix, "2026-12-01", "side", 240.0, [f], "baseball_swing", store=tmp_path / "store")
        got[prefix] = ses["swings"][0]["metrics"]
        assert np.array_equal(np.load(tmp_path / "store" / prefix / "2026-12-01" / "swing_01.npy"), J)   # 生を残す
    assert abs(got["s3"]["phases"]["contact"] - contact * k) <= k
    assert got["s3"]["phases"] != got["gv"]["phases"]          # 時系列の手法には手を加えない


@pytest.mark.parametrize("fps, method, same", [(30, "SAM 3D Body", True), (60, "SAM 3D Body", True),
                                               (240, "SAM 3D Body", False), (240, "GVHMR", True)])
def test_normal_speed_footage_is_left_alone(fps, method, same):
    from tools import lesson
    J = np.random.default_rng(0).normal(size=(40, 24, 3))
    assert np.array_equal(lesson.steady(J, fps, method), J) == same


def test_two_sports_are_refused_not_crashed(tmp_path):
    from tools import lesson
    _record(tmp_path, "s01", "2026-12-01", "golf_swing")
    _record(tmp_path, "s01", "2026-12-15", "tennis_serve")
    rep = lesson.build_report("s01", store=tmp_path / "store")
    assert not rep["comparable"] and rep["reasons"] == ["競技が違います（前回 ゴルフ スイング、今回 テニス サーブ）"]


def test_wrong_options_stop_before_the_reconstruction(monkeypatch):
    """復元は1本に数分かかる。向きやテーマの書き間違いは、その前に止める。"""
    from tools import lesson
    monkeypatch.setattr(lesson, "reconstruct", lambda *a: pytest.fail("復元が始まってしまった"))
    base = ["lesson.py", "add", "--student", "s01", "--fps", "60", "--videos", "x.mp4"]
    for extra in (["--domain", "tennis_serve", "--view", "face_on"],
                  ["--view", "face_on", "--focus", "spine_tilt_change_deg"]):
        monkeypatch.setattr("sys.argv", base + extra)
        with pytest.raises(SystemExit):
            lesson.main()


def test_student_name_cannot_escape_the_store(tmp_path):
    from tools import lesson
    with pytest.raises(SystemExit):
        lesson.load("../secret", "2026-12-01", store=tmp_path)
