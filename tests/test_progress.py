"""前回との比較: 揺れを変化と呼ばないこと、比べてはいけない組を断ること。"""
import json

import numpy as np
import pytest

from analysis import progress as P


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


def test_front_view_puts_the_golfers_right_on_the_left():
    """正面の絵が鏡像にならないこと。カメラ空間（上が -Y）でも同じ。"""
    from core.skeleton import L_SHOULDER, R_SHOULDER
    from tests.synth import synth_serve
    J, _ = synth_serve(fps=30)                          # y が上、右手は +x、-z を向く
    cam = J * np.array([-1.0, -1.0, 1.0])               # OpenCV 慣習（掌性は保つ）
    for joints in (J, cam):
        p = np.array(P.pose_images(joints, {"address": 0}, "face_on")["address"])
        assert p[R_SHOULDER, 0] < p[L_SHOULDER, 0]
        assert p[:, 1].min() == pytest.approx(0, abs=1e-6)


def test_lesson_round_trip(tmp_path):
    """記録 → 比較 → JSON。同じ人の同じスイングなら、どこも「変わった」にならない。"""
    from tests.test_serve_analysis import _golf_swing
    from tools import lesson
    rng = np.random.default_rng(0)
    swing = _golf_swing()
    J = swing[0] if isinstance(swing, tuple) else swing
    for day in ("2026-12-01", "2026-12-15"):
        files = []
        for i in range(5):
            f = tmp_path / f"{day}_{i}" / "s3_joints.npy"
            f.parent.mkdir()
            np.save(f, J + rng.normal(0, 0.002, J.shape))
            files.append(f)
        lesson.add("s01", day, "face_on", 30.0, files, "golf_swing", "head_move_cm", store=tmp_path / "store")
    rep = lesson.build_report("s01", store=tmp_path / "store")
    assert rep["comparable"] and rep["before"]["n"] == rep["after"]["n"] == 5
    assert set(rep["after"]["poses"]) == {"address", "top", "impact", "finish"}
    lesson._dump(tmp_path / "r.json", rep)
    json.loads((tmp_path / "r.json").read_text())


def test_student_name_cannot_escape_the_store(tmp_path):
    from tools import lesson
    with pytest.raises(SystemExit):
        lesson.load("../secret", "2026-12-01", store=tmp_path)
