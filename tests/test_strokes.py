"""ラリーから1人の打球を見つけ、フォア・バック・サーブに分けて測る。"""
import io
import json
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import analysis
import domains
from analysis import progress as P
from core import skeleton as S
from domains.sports import SPORT_OF, SPORTS, VIEWS
from domains.tennis_stroke import stroke_of
from pipeline import people, reconstruction, records, report
from pipeline import strokes as F
from tests.synth import CAMERAS, filmed_pitch, filmed_serve, synth_pitch, synth_serve, synth_stroke

KINDS, HANDS = ("forehand", "backhand"), ("right", "left")
TENNIS, PITCHING = SPORTS["tennis"], SPORTS["pitching"]


def _measure(J, T, kind, fps=60.0, **kw):
    return analysis.analyze(J, fps, f"tennis_{kind}", known={"contact": T["contact"]}, **kw)[0]


# -- 測る --------------------------------------------------------------------
@pytest.mark.parametrize("up", [-1, 1])
@pytest.mark.parametrize("camera", CAMERAS)
@pytest.mark.parametrize("hand", HANDS)
@pytest.mark.parametrize("kind", KINDS)
def test_every_camera_position_and_hand_gives_the_same_answer(kind, hand, camera, up):
    J, T = synth_stroke(kind, hand, camera, up=up)
    assert stroke_of(J, hand, T["contact"] * 60) == f"tennis_{kind}"
    m = _measure(J, T, kind)
    assert m["racket_side"] == T["racket_side"]
    side_on = camera.startswith("side")
    got = {"height_cm": m["contact_height_cm"], "elbow_deg": m["elbow_at_contact_deg"], "turn_deg": m["shoulder_turn_deg"],
           **({"ahead_cm": m["contact_ahead_cm"], "lean_net": m["lean_forward_deg"]} if side_on else
              {"apart_cm": m["contact_apart_cm"], "lean_ball": m["lean_to_ball_deg"]})}
    for k, v in got.items():
        assert v == pytest.approx(T[k], abs=1.0), k
    ph = m["phases"]
    assert ph["takeback"] < ph["contact"] < ph["finish"] and abs(ph["contact"] / 60 - T["contact"]) < 0.01


@pytest.mark.parametrize("up", [-1, 1])
def test_a_serve_is_told_from_a_stroke_by_how_high_the_hand_is(up):
    """ラリーの中で、打ったあとに手を高く上げても、サーブにはしないこと。"""
    assert stroke_of(filmed_serve(60) * [1, -up, 1], "right", 1.21 * 60) == "tennis_serve"
    J, T = synth_stroke(up=up)
    c = round(T["contact"] * 60)
    J[c + 15:, S.R_WRIST] = J[c + 15:, S.HEAD] + [0, 0.6 * up, 0]
    assert stroke_of(J, "right", c) == "tennis_forehand"


def test_contact_between_two_frames_is_not_rounded():
    """30fps では1コマで手が25cm進む。音で決めた時刻をコマに丸めると、10cm以上狂うことがある。"""
    for contact in (1.200, 1.208, 1.217, 1.225):
        J, T = synth_stroke(camera="behind", fps=30.0, contact=contact)
        assert _measure(J, T, "forehand", 30.0)["contact_apart_cm"] == pytest.approx(T["apart_cm"], abs=3)
        J, T = synth_stroke(camera="side_right", fps=30.0, contact=contact)
        assert _measure(J, T, "forehand", 30.0)["contact_ahead_cm"] == pytest.approx(T["ahead_cm"], abs=3)


@pytest.mark.parametrize("away, seen", [(0.3, False), (-0.3, True)])
def test_a_hand_behind_the_body_gives_no_contact_numbers(away, seen):
    """カメラから見えない手の位置は、復元の推測。体の手前にあれば写っているので測る。"""
    J, T = synth_stroke(camera="side_left")
    i = int(T["contact"] * 60) + 1
    J[i, S.R_WRIST] = (J[i, S.NECK] + J[i, S.PELVIS]) / 2 + [0, 0, away]
    m = _measure(J, T, "forehand")
    assert {np.isfinite(m[k]) for k in ("contact_ahead_cm", "contact_height_cm", "elbow_at_contact_deg")} == {seen}
    assert all(np.isfinite(m[k]) for k in ("knee_min_deg", "shoulder_turn_deg", "lean_forward_deg"))


@pytest.mark.parametrize("hand", HANDS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_end_of_the_swing_is_where_the_hand_goes_furthest_around(kind, hand):
    """腕が前へ伸びたところで手はいったん遅くなる。そこを振り終わりにしないこと。"""
    J, T = synth_stroke(kind, hand, "side_right")
    c = round(T["contact"] * 60)
    order = [*range(c + 5), *[c + 4] * 6, *range(c + 5, c + 15), *range(c + 14, c, -1)]    # 途中で止まり、振り切ってから戻る
    assert _measure(J[order], T, kind)["phases"]["finish"] == pytest.approx(c + 20, abs=1)


@pytest.mark.parametrize("hand", HANDS)
def test_how_long_both_hands_stay_on_the_racket(hand):
    J, T = synth_stroke(hand=hand, camera="side_right")
    hit, other = (S.R_WRIST, S.L_WRIST) if hand == "right" else (S.L_WRIST, S.R_WRIST)
    c = round(T["contact"] * 60)
    for back, pct in ((0.6, 60), (0.99, 100)):
        off = round((T["contact"] - 0.75 + 0.06 * np.log(back / (1 - back))) * 60)      # 肩が back まで回ったところで離す
        J[:, other] = J[:, hit] + [0, 0.8, 0]
        J[:off + 1, other] = J[:off + 1, hit] + [0, 0.1, 0]
        assert _measure(J, T, "forehand")["both_hands_pct"] == pytest.approx(pct, abs=5)
    J[c + 10, hit] = J[c + 10, S.L_SHOULDER if hand == "right" else S.R_SHOULDER] + [0.2, 0, 0]
    assert _measure(J, T, "forehand")["wrap_cm"] == pytest.approx(20)
    assert np.isnan(_measure(J[:c + 20], T, "forehand")["wrap_cm"])                     # 振り抜く前に切れた動画
    J, T = synth_stroke("backhand", hand)
    assert not {"both_hands_pct", "wrap_cm"} & set(_measure(J, T, "backhand"))


def test_a_leg_lifted_while_running_is_not_a_deep_knee_bend():
    J, T = synth_stroke()
    m = _measure(J, T, "forehand")
    i = int((T["contact"] - 0.1) * 60)
    J[i, [S.L_ANKLE, S.L_FOOT]] += [0, -0.5, 0.3]                       # 左足を後ろへ高く上げる（上は -Y）
    assert _measure(J, T, "forehand")["knee_min_deg"] == pytest.approx(m["knee_min_deg"], abs=0.5)


def test_a_backhand_among_forehands_is_pointed_out():
    ses = []
    for mix in ((), (2,)):
        swings = []
        for i in range(5):
            J, T = synth_stroke("backhand" if i in mix else "forehand")
            swings.append({"metrics": _measure(J, T, "forehand")})
        ses.append({"domain": "tennis_forehand", "view": "behind", "method": "SAM 3D Body", "fps": 60.0, "swings": swings})
    assert P.comparable(ses[0], ses[0]) == []
    assert "今回の3本目" in P.comparable(*ses)[0]


@pytest.mark.parametrize("view", VIEWS)
def test_five_strokes_are_enough_for_a_verdict(view):
    """指標を増やしすぎると、補正で「何が起きても本数不足」になる。テーマを決めない回でも判定できること。"""
    for kind in KINDS:
        keys = P.progress_metrics(f"tennis_{kind}", view)
        assert P.smallest_p(5, 5) * len(keys) <= P.ALPHA
        assert ("contact_ahead_cm" in keys) == (view == "side") and ("contact_apart_cm" in keys) == (view == "front")


# -- 見つける ----------------------------------------------------------------
def _seen(J, camera="behind", wide=1920, high=1080, torso_px=150):
    """3Dの動きを、カメラに写った2Dの点にする。"""
    order = (S.HEAD, S.NECK, S.L_SHOULDER, S.R_SHOULDER, S.L_ELBOW, S.R_ELBOW, S.L_WRIST, S.R_WRIST, S.PELVIS,
             S.L_HIP, S.R_HIP, S.L_KNEE, S.R_KNEE, S.L_ANKLE, S.R_ANKLE)
    return J[:, order, :2] * torso_px / 0.42 + [wide / 2, high * 0.75]


@pytest.mark.parametrize("camera", CAMERAS)
@pytest.mark.parametrize("hand", HANDS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_2d_guess_agrees_with_the_real_stroke(kind, hand, camera):
    J, T = synth_stroke(kind, hand, camera, fps=30.0)
    t = np.arange(len(J)) / 30.0
    assert F.kind_of(t, _seen(J), T["contact"], camera.split("_")[0], hand) == kind


def _sound(at, seconds, sr=22050, loud=1.0, seed=0):
    """背景の雑音に、短く鋭い音を足したもの。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, int(seconds * sr))
    for a in at:
        n = int(0.02 * sr)
        i = int(a * sr)
        x[i:i + n] += rng.normal(0, 0.5, n) * np.exp(-np.arange(n) / (0.004 * sr))
    return (x * loud).astype(np.float32)


@pytest.mark.parametrize("loud", [1.0, 0.02])
def test_hit_sounds_are_timed_within_half_a_frame(loud):
    at = [2.0, 7.513, 63.25]                                            # 1分ごとの区切りもまたぐ
    times, strength = F.hits(_sound(at, 70, loud=loud), 22050)
    strong = times[strength > F.MIN_SOUND]
    assert len(strong) == 3 and np.allclose(strong, at, atol=0.008)


def test_the_hit_nearest_to_the_3d_contact_is_heard(monkeypatch):
    """1本だけの動画では、3Dの動きから見た打点の近くの音を採る。遠い音・鈍い音・音の無い動画では、何も言わない。"""
    late = 3.43 / F.SOUND_MPS
    monkeypatch.setattr(F, "extract_samples", lambda v, sr: _sound([1.0, 2.0 + late], 4))
    assert F.hit_near("x.mp4", 2.06, 3.43) == pytest.approx(2.0, abs=0.008)
    assert F.hit_near("x.mp4", 2.3, 3.43) is None
    monkeypatch.setattr(F, "extract_samples", lambda v, sr: _sound([], 4))
    assert F.hit_near("x.mp4", 2.06, 3.43) is None

    def silent(v, sr):
        raise subprocess.CalledProcessError(1, "ffmpeg")
    monkeypatch.setattr(F, "extract_samples", silent)
    assert F.hit_near("x.mp4", 2.06, 3.43) is None


def _rally(gap=2.0):
    """ラリー: 3秒に本人のフォア、5秒に相手の打球（本人は動かない）、7秒に本人のバック、9秒は素振り。"""
    rest = synth_stroke("forehand")[0][:1]
    J = np.repeat(rest, 11 * 30, axis=0)
    for kind, contact in (("forehand", 3.0), ("backhand", 7.0), ("forehand", 9.0)):
        j, T = synth_stroke(kind, fps=30.0, contact=1.2)
        i = int(round((contact - T["contact"]) * 30))
        J[i:i + len(j)] = j
    return np.arange(len(J)) / 30.0, _seen(J)


def test_only_the_players_own_hits_are_taken():
    t, xy = _rally()
    late = F.sound_delay(150, 1920)
    sound = F.hits(_sound([3.0 + late, 5.0, 7.0 + late], 11), 22050)
    got = F.strokes(t, xy, sound, 1920, 1080, TENNIS, "behind", "right")
    assert [(c["kind"], c["problem"]) for c in got] == [("forehand", None), ("backhand", None)]
    assert [c["at"] for c in got] == pytest.approx([3.0, 7.0], abs=0.01)           # 音の遅れを戻している


@pytest.mark.parametrize("hand", HANDS)
def test_pitches_are_found_without_sound(hand):
    """5秒と13秒に投げる。間に、腕を軽く回す（投球の3分の1の速さ）。1球を二重に数えず、リリースのあたりを指すこと。"""
    J, T = synth_pitch(hand, fps=30.0)
    back = np.linspace(0, 1, 45)[:, None, None]
    J = np.concatenate([J, J[-1:] * (1 - back) + J[:1] * back])                    # 投げ終わってから、元の場所へ歩いて戻る
    whole, r, wrist = np.repeat(J[:1], 18 * 30, axis=0), T["release"], S.R_WRIST if hand == "right" else S.L_WRIST
    for at in (5, 13):
        whole[at * 30 - r:at * 30 - r + len(J)] = J
    turn = np.arange(60) / 60 * 2 * np.pi
    whole[270:330, wrist] += 0.35 * np.c_[np.cos(turn) - 1, np.sin(turn), 0 * turn]
    t, xy = np.arange(len(whole)) / 30, _seen(whole)
    got = F.strokes(t, xy, None, 1920, 1080, PITCHING, "side", hand)
    assert [(c["kind"], c["problem"]) for c in got] == [("pitch", None)] * 2 and "sound" not in got[0]
    assert [c["at"] for c in got] == pytest.approx([5, 13], abs=2 / 30)
    assert F.arm_speed(t, xy)[270:330].max() > 1                                   # 回した腕は、見えてはいる


@pytest.mark.parametrize("name", SPORT_OF)
def test_each_clip_is_long_enough_for_everything_that_is_shown(name):
    """切り出した1本に、画面に出す局面がすべて入ること。"""
    d, (kind,) = domains.get(name), [k for k in SPORTS[SPORT_OF[name]].kinds.values() if k.domain == name]
    J = {"tennis_serve": lambda: synth_serve(fps=60)[0], "baseball_pitch": lambda: synth_pitch(fps=60)[0]}.get(
        name, lambda: synth_stroke(name.split("_")[1])[0])()
    ph = analysis.analyze(J, 60.0, name)[0]["phases"]
    first, last = (ph[k] / 60 - ph[d.key_phase] / 60 for k in (d.report_phases[0], d.report_phases[-1]))
    assert first > -kind.before and last < kind.after and d.key_phase in d.report_phases
    assert set(d.views) <= set(VIEWS) and d.one and d.unit and d.target


def test_the_screen_explains_every_sport():
    """スポーツを足したのに、撮り方の説明を書き忘れると、画面が開かない。"""
    guide = (Path(F.__file__).parents[1] / "web/upload.js").read_text().split("const GUIDE = {")[1].split("\n};")[0]
    assert set(re.findall(r"^  (\w+): \{$", guide, re.M)) == set(SPORTS)


@pytest.mark.parametrize("why, spoil", [
    ("別の人か場面", lambda xy: xy.__setitem__((slice(88, None), slice(None), 0), xy[88:, :, 0] + 500)),
    ("見えなくなる", lambda xy: xy.__setitem__(slice(75, 84), np.nan)),
    ("画面の端", lambda xy: xy.__setitem__((..., 0), xy[..., 0] - 900)),
    ("足が見えていない", lambda xy: xy.__setitem__((slice(None), people.ANKLES), np.nan)),
])
def test_strokes_that_cannot_be_rebuilt_are_set_aside(why, spoil):
    t, xy = _rally()
    assert F.problem(t, xy, 3.0, 1920, "tennis_forehand", "behind") is None
    spoil(xy)
    assert why in F.problem(t, xy, 3.0, 1920, "tennis_forehand", "behind")


def test_a_serve_from_the_front_is_set_aside():
    """前から撮ったサーブは、測り方を決めていない。クラウドに送る前に分かること。"""
    t, xy = _rally()
    why = {view: F.problem(t, xy, 3.0, 1920, "tennis_serve", view) for view in VIEWS}
    assert "横か後ろから" in why.pop("front") and set(why.values()) == {None}


def test_the_small_picture_of_a_serve_leaves_room_for_the_racket():
    """伸ばした手が切れず、その上にも余白が残ること。合成した人は胴が短い（0.42m）ので、実際の人ではこの倍ほど空く。"""
    J = filmed_serve(60)
    P = _seen(J, torso_px=100)
    c = {"start": 0.0, "end": (len(J) - 1) / 60}
    top = F.window(np.arange(len(J)) / 60, P, c, TENNIS.about("overhead"), 1920, 1080)[1] * 1080
    assert (np.nanmin(P[:, F.WRISTS, 1]) - top) / (100 / 0.42) > 0.25


@pytest.mark.parametrize("torso_px", [60, 130, 200])
def test_the_small_picture_holds_the_whole_pitch(torso_px):
    """横へ大きく動いても、始めから終わりまで体が切れないこと。大きく写っていて正方形に収まらなければ、横長に切り出す。"""
    J, _ = synth_pitch(fps=60.0)
    P = _seen(J - [0.6, 0, 0], torso_px=torso_px)
    x, y, w, h = F.window(np.arange(len(J)) / 60, P, {"start": 0.0, "end": (len(J) - 1) / 60}, PITCHING.about("pitch"), 1920, 1080)
    box = np.array([[x, y], [x + w, y + h]]) * [1920, 1080]
    seen = np.clip(P, 0, [1920, 1080])
    assert (seen >= box[0] - 1e-6).all() and (seen <= box[1] + 1e-6).all()
    assert (w * 1920 > h * 1080 + 1) == (torso_px == 200)


def test_a_passer_by_does_not_take_over():
    """追っている人より大きく写る人が横切っても、追う相手を変えない。"""
    t, xy = _rally()
    person = lambda q: np.concatenate([q, np.ones((15, 1))], axis=1).tolist()
    frames = [{"t": a, "people": [person(q)] + ([person(q * 2 - [0, 800])] if 40 < i < 60 else [])}
              for i, (a, q) in enumerate(zip(t, xy))]
    assert np.allclose(people.follow(frames), xy)


def test_the_box_goes_around_the_largest_person(monkeypatch, tmp_path):
    """復元に渡す枠。手足の先より外側にあり、見えないコマや関節は前後からつなぎ、画面からはみ出さないこと。"""
    big = np.c_[np.linspace(300, 420, 15), np.linspace(100, 500, 15), np.ones(15)]
    small = np.c_[np.linspace(900, 920, 15), np.linspace(400, 480, 15), np.ones(15)]
    frames = [{"t": i / 30, "people": [small.tolist()] if i == 5 else [small.tolist(), (big + [2 * i, 0, 0]).tolist()]}
              for i in range(20)]
    for i in (10, 11):                                                  # 足首だけ見えないコマ。枠が膝までに縮まない
        for ankle in people.ANKLES:
            frames[i]["people"][1][ankle][2] = 0.0
    monkeypatch.setattr(people, "read_poses", lambda v: {"width": 1000, "height": 540, "frames": frames})
    monkeypatch.setattr(people, "video_info", lambda v: {"frames": 40, "fps": 60.0})
    box = people.person_boxes(tmp_path / "x.mp4")
    assert box.shape == (40, 4)
    left = 300 + np.arange(40.0)                                        # 1コマに1px、右へ動く
    assert np.all(box[2:-4, 0] < left[2:-4] - 20) and np.all(box[2:-4, 2] > left[2:-4] + 120 + 20)
    assert np.all(box[:, 1] < 80) and np.all(box[:, 3] == 540)
    assert np.abs(np.diff(box, axis=0)).max() < 3                       # 小さい人へ跳ばない


# -- 記録する ------------------------------------------------------------------
@pytest.fixture
def rally(monkeypatch, tmp_path):
    """切り出したフォルダと、クラウドの代わり。(本当の打ち方, 2Dの目安) を1本ずつ渡す。"""
    made, sent, folder = {}, [], tmp_path / "clips"
    folder.mkdir()

    def cut(*strokes, stranger=(), view="side", sport="tennis"):
        rows = []
        for n, (real, guess) in enumerate(strokes, 1):
            if real in HANDS:                                # 投球。投げる手を渡す
                J, T = filmed_pitch(real, fps=30.0)
                T["contact"] = T["release"] / 30
            else:
                J, T = (filmed_serve(), {"contact": 1.21}) if real == "serve" else synth_stroke(real or "forehand", camera="side_right", fps=30.0)
            J = (J if real else J[:1].repeat(len(J), axis=0)) + np.random.default_rng(n).normal(0, 0.001, J.shape)
            name = f"{n:02d}_{guess or 'unknown'}.mp4"
            (folder / name).write_bytes(bytes([n]))
            box = [0, 0, 300, 1080] if n in stranger else [800, 200, 1200, 1000]
            made[name] = {"s3_joints.npy": J, "s3_boxes.npy": np.array([box] * len(J), float)}
            rows.append({"no": n, "kind": guess, "clip": name, "at_in_clip": T["contact"], "where": [0.5, 0.5]})
        (folder / "strokes.json").write_text(json.dumps({"mark": "0123456789ab", "view": view, "sport": sport, "hand": "right", "fps": 30, "lens_mm": 24, "strokes": rows}))

    @contextmanager
    def fake(parts):
        def send(part, video, inputs):
            assert inputs["lens_mm"] == 24                  # スマホの1倍
            sent.append(int(video.name[:2]))
            out = {}
            for name, a in made[video.name].items():
                np.save(buf := io.BytesIO(), a)
                out[name] = buf.getvalue()
            return out
        yield send

    monkeypatch.setattr(reconstruction, "cloud", fake)
    monkeypatch.setattr(reconstruction, "person_boxes", lambda v: np.zeros((1, 4)))
    for module in (reconstruction, records):
        monkeypatch.setattr(module, "video_info", lambda p: {"seconds": 1.9, "fps": 30.0, "width": 1920, "height": 1080})
    run = lambda drop=(), **kw: {ses["domain"].split("_")[1]: ses for ses in records.add_clips(
        "s01", "2026-12-24", folder, "sam3d", set(drop), store=tmp_path / "store", **kw)}
    return SimpleNamespace(cut=cut, run=run, sent=sent, store=tmp_path / "store")


FORE, BACK, SERVE = ("forehand",) * 2, ("backhand",) * 2, ("serve", "overhead")


def test_clips_are_sorted_by_the_3d_motion_not_the_2d_guess(rally):
    rally.cut(FORE, ("forehand", "backhand"), ("backhand", None), ("serve", "forehand"), SERVE, FORE)
    got = rally.run(drop=[6])
    assert sorted(rally.sent) == [1, 2, 3, 4, 5]                        # 外した番号は送らない
    assert {k: len(v["swings"]) for k, v in got.items()} == {"forehand": 2, "backhand": 1, "serve": 2}
    assert got["forehand"]["swings"][0]["known"] == {"contact": 1.21} and got["forehand"]["lens_mm"] == 24
    reports = report.build_reports("s01", store=rally.store)
    assert sorted((r["domain_label"], r["after"]["n"]) for r in reports) == [("テニス サーブ", 2), ("テニス バックハンド", 1), ("テニス フォアハンド", 2)]


def test_a_theme_goes_only_to_the_strokes_that_measure_it(rally):
    rally.cut(FORE, SERVE)
    with pytest.raises(SystemExit, match="contact_apart_cm"):           # 前からしか測れない
        rally.run(focus="contact_apart_cm")
    assert not rally.sent
    assert {k: v["focus"] for k, v in rally.run(focus="min_knee_deg_overall").items()} == {"forehand": None, "serve": "min_knee_deg_overall"}


def test_a_serve_that_cannot_be_measured_from_there_is_left_out(rally, capsys):
    """前からの動画では、2D でフォアに見えたものが、3D ではサーブだったとき。"""
    rally.cut(FORE, ("serve", "forehand"), view="front")
    assert set(rally.run()) == {"forehand"} and "2番はサーブです" in capsys.readouterr().out


def test_clips_of_someone_else_or_without_a_swing_are_left_out(rally, capsys):
    rally.cut(FORE, FORE, (None, "forehand"), stranger=(2,))
    assert len(rally.run()["forehand"]["swings"]) == 1
    said = capsys.readouterr().out
    assert "2番は、別の人" in said and "3番は、フォアかバックか分からない" in said


def test_a_wrong_number_can_be_taken_out_later(rally):
    rally.cut(FORE, FORE, BACK)
    assert set(rally.run()) == set(KINDS)
    with pytest.raises(SystemExit, match="--redo"):                     # 黙って二重に数えない
        rally.run(drop=[2])
    assert len(rally.run(drop=[2, 3], redo=True)["forehand"]["swings"]) == 1
    assert [r[1] for r in records.recorded("s01", rally.store)] == ["tennis_forehand"]      # 外したバックは残らない
    assert len(rally.sent) == 3                                         # 復元はやり直さない


def test_a_long_rally_is_sampled_evenly():
    """上限を超えたら、始めの数本ではなく、始めから終わりまで均等に選ぶ。"""
    many = [{"no": n, "kind": "forehand", "clip": f"{n:02d}_forehand.mp4"} for n in range(1, 21)]
    many.append({"no": 21, "kind": "forehand", "clip": None})           # 切り出せなかったもの
    assert [c["no"] for c in records.pick(many, set(), 5, TENNIS)] == [1, 6, 11, 15, 20]
    with pytest.raises(SystemExit, match="99"):
        records.pick(many, {99}, 5, TENNIS)


def test_pitches_are_recorded_by_the_3d_motion_alone(rally, capsys):
    """リリースのコマは3Dの動きから決め、2Dで見つけた時刻は使わない。反対の腕で投げたものは、別の人かもしれないので外す。"""
    rally.cut(("right", "pitch"), ("right", "pitch"), ("left", "pitch"), sport="pitching")
    ses = rally.run()["pitch"]
    said = capsys.readouterr().out
    assert len(ses["swings"]) == 2 and not any("known" in s for s in ses["swings"]) and "3番は、選んだほうと反対の腕" in said
    assert ses["domain"] == "baseball_pitch" and [s["metrics"]["phases"]["release"] for s in ses["swings"]] == [80, 80]
    (made,) = report.build_reports("s01", store=rally.store)
    assert (made["domain_label"], made["unit"], made["after"]["n"]) == ("野球 投球", "球", 2)


# -- 3D復元を確かめる -----------------------------------------------------------
@pytest.fixture
def stood_still(tmp_path):
    """その場で打つ1本。(関節列のパス, 鏡像の関節列のパス)。人物の箱は手足の先まで囲む。"""
    J, _ = synth_stroke("backhand", camera="behind")
    J = J + [0, 0, 6 - J[..., 2].mean()]
    u = J[..., 0] / J[..., 2] * 1200 + 960
    boxes = np.stack([u.min(1), u.min(1), u.max(1), u.max(1)], 1)
    paths = []
    for name, sign in (("ok", 1), ("mirrored", -1)):
        d = tmp_path / name
        d.mkdir()
        np.save(d / "s3_joints.npy", J * [sign, 1, 1])
        np.save(d / "s3_boxes.npy", boxes)
        paths.append(d / "s3_joints.npy")
    return paths


def test_a_mirrored_body_is_caught_even_when_the_player_stands_still(stood_still):
    """腕の振りで箱が動いても「左右が逆」と誤って止めず、本当に逆のときは止めること。"""
    ok, mirrored = stood_still
    check = lambda p: reconstruction.check_left_right(p, np.load(p))
    check(ok)
    with pytest.raises(SystemExit, match="逆向き"):
        check(mirrored)
    for p in (ok, mirrored):                                            # 組み合わせた関節でも、枠は SAM 3D Body のものを使う
        np.save(p.with_name("gs_joints.npy"), np.load(p))
    check(ok.with_name("gs_joints.npy"))
    with pytest.raises(SystemExit, match="逆向き"):
        check(mirrored.with_name("gs_joints.npy"))


def test_a_foot_still_in_the_video_is_still_in_3d():
    """奥行きが1コマごとに揺れても、止まっている足は止まり、骨の長さは変わらないこと。"""
    from core.feet import pin_feet_by_video
    from core.skeleton import LEGS
    J, _ = synth_stroke("backhand", camera="behind")
    J = np.repeat(J[:1], 60, 0) + [0, 0, 6 - J[0, S.PELVIS, 2]]
    J[30:, [S.R_ANKLE, S.R_FOOT]] += [0.3, 0, 0]                    # 途中で右足だけ踏み替える
    rng = np.random.default_rng(0)
    noisy = J * (1 + rng.normal(0, 0.02, (60, 1, 1)))               # 視線方向に約12cm。映像上は動かない
    noisy[:, [S.L_ANKLE, S.L_FOOT]] *= 1 + rng.normal(0, 0.005, (60, 1, 1))
    out = pin_feet_by_video(noisy, 30.0)
    moved = lambda X, j, a, b: np.ptp(X[a:b, j], axis=0).max()
    assert moved(noisy, S.L_ANKLE, 0, 60) > 0.3
    assert max(moved(out, S.L_ANKLE, 0, 60), moved(out, S.R_ANKLE, 0, 30), moved(out, S.R_ANKLE, 30, 60)) < 0.02
    assert out[45, S.R_ANKLE, 0] - out[15, S.R_ANKLE, 0] == pytest.approx(0.3, abs=0.03)
    for h, k, a, toe in LEGS:
        for p, q in ((h, k), (k, a), (a, toe)):
            np.testing.assert_allclose(np.linalg.norm(out[:, p] - out[:, q], axis=1),
                                       np.linalg.norm(noisy[:, p] - noisy[:, q], axis=1), atol=1e-6)


def test_without_a_still_foot_nothing_is_pinned():
    from core.feet import pin_feet_by_video
    J, _ = synth_stroke("backhand", camera="behind")
    running = np.repeat(J[:1], 60, 0) + [0, 0, 6] + np.arange(60)[:, None, None] * [0.1, 0, 0]
    assert pin_feet_by_video(running, 30.0) is None
