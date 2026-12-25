"""お手本と横に並べるページ: 足と床、左右、切り出す枠。お手本の動画の、速さとカメラの直し方。"""
import re
import shutil
import subprocess
import zlib
from functools import partial
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image

import domains
from core import skeleton as S
from core import surface
from core.feet import pin_feet_by_video, still_feet
from core.geometry import focal_px
from pipeline import reference as R
from pipeline import side_by_side as C
from tests.synth import filmed as _filmed
from tests.synth import filmed_pitch
from tests.synth import skin as _skin

FPS = 60.0


# -- 体の表面を、見るための座標に置く -----------------------------------------------
@pytest.mark.parametrize("slope", [0.0, 0.12])
def test_standing_feet_stay_put_on_a_level_floor(slope):
    J, T = _filmed(slope, shake=0.01)
    held = surface.hold_feet(J, _skin(J), FPS)
    N, V = surface.place(held, slope, *held["joints"][round(T["contact"] * FPS), S.PELVIS, [0, 2]])
    raw = np.ptp(J[:, S.L_ANKLE], axis=0).max()
    for ankle, toe in ((S.L_ANKLE, S.L_FOOT), (S.R_ANKLE, S.R_FOOT)):
        assert np.ptp(N[:, ankle], axis=0).max() < 0.02 < 0.2 < raw
        sole = V[:, held["where"][0] == surface.BONES.index((ankle, toe)), 1].min(1)
        assert np.abs(sole).max() < 0.01                                # 浮きも、めり込みもしない


def _step(J, lift, heading):
    """右足のつま先を置いたまま、かかとを lift [°] まで上げ、上から見た向きを heading [°] にする。"""
    up, way = np.radians(lift) * np.ones(len(J)), np.radians(heading) * np.ones(len(J))
    J = J.copy()
    J[:, S.R_ANKLE] = J[:, S.R_FOOT] - 0.2 * np.c_[np.cos(up) * np.cos(way), np.sin(up), np.cos(up) * np.sin(way)]
    return J


def _way(J):
    d = J[:, S.R_FOOT] - J[:, S.R_ANKLE]
    return np.degrees(np.unwrap(np.arctan2(d[:, 2], d[:, 0])))


def test_the_toe_stays_while_the_heel_lifts():
    """足の真ん中で止めると、残っているはずのつま先が滑る。"""
    J, _ = _filmed(shake=0.01)
    J = _step(J, np.interp(np.arange(len(J)), [15, 45], [25, 70]), 0)
    N = pin_feet_by_video(J, FPS)
    assert np.ptp(N[:, S.R_FOOT], axis=0).max() < 0.02
    assert np.ptp(N[:, S.R_ANKLE], axis=0).max() > 0.08


@pytest.mark.parametrize("turn, held", [(25 * np.sin(np.arange(500) / 9), True), (np.linspace(0, 90, 60), False)])
def test_a_standing_foot_turns_only_when_the_video_shows_it(turn, held):
    """横から見える足の向きは、映像にほとんど表れない。復元の揺れは止め、本当に回ったときは付いていく。"""
    J, _ = _filmed()
    turn = np.resize(turn, len(J)) if held else np.interp(np.arange(len(J)), np.arange(60), turn)
    N = pin_feet_by_video(_step(J, 25, turn), FPS)
    assert np.ptp(N[:, S.R_FOOT], axis=0).max() < 0.02
    assert (np.ptp(_way(N)) < 10) if held else (np.ptp(_way(N)) > 60)


def test_letting_go_of_a_foot_does_not_jolt_the_body():
    """右足を止めたあと、奥行きの違う左足へ踏み替えても、体が跳ねないこと。"""
    J, _ = _filmed(shake=0.01)
    t = np.arange(len(J))
    for leg, (a, b), apart in (((S.L_KNEE, S.L_ANKLE, S.L_FOOT), (len(J) // 2, len(J)), 0.3), ((S.R_KNEE, S.R_ANKLE, S.R_FOOT), (0, len(J) // 2), -0.3)):
        away = np.clip(np.maximum(a - t, t - b + 1), 0, 8) / 8
        J[:, leg[1:]] += (np.c_[apart * away, -0.1 * away, 0.2 * away])[:, None]
    N = pin_feet_by_video(J, FPS)
    assert np.abs(np.diff(N[:, S.PELVIS], 2, axis=0)).max() < 0.03


def test_the_body_is_not_mirrored():
    """画面の右にあるものは右に、カメラに近いものは手前に置くこと。"""
    J, T = _filmed()
    c = round(T["contact"] * FPS)
    held = surface.hold_feet(J, _skin(J), FPS)
    N, _ = surface.place(held, 0.0, *J[c, S.PELVIS, [0, 2]])
    seen, put = (X[c] - X[c, S.PELVIS] for X in (J, N))
    np.testing.assert_allclose(put, seen * [1, -1, -1], atol=0.02)


def test_the_surface_is_stored_small_and_comes_back_exactly():
    """1コマで int16 の端から端へ跳んでも、1つも違わずに戻ること。"""
    J, _ = _filmed(shake=0.001)
    V = ((_skin(J) - J[:, :1]) * 1e4).round().astype(np.int16)
    np.testing.assert_array_equal(surface.unpack(surface.pack(V)), V)
    small = zlib.compress(surface.pack(V).tobytes())
    assert len(small) < 0.4 * V.nbytes and len(small) < 0.6 * len(zlib.compress(V.tobytes()))
    wild = np.random.default_rng(0).integers(-32768, 32768, (5, 7, 3), np.int16)
    wild[1:3, 0] = [[-32768] * 3, [32767] * 3]
    np.testing.assert_array_equal(surface.unpack(surface.pack(wild)), wild)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js がありません")
def test_the_page_unpacks_what_was_packed_here(tmp_path):
    """小さくするのは Python、戻すのは画面の JavaScript。片方だけ変えて3Dが壊れないよう、同じ値に戻ることを確かめる。"""
    V = np.random.default_rng(1).integers(-32768, 32768, (4, 9, 3), np.int16)
    (tmp_path / "v.bin").write_bytes(zlib.compress(surface.pack(V).tobytes()))
    page = (Path(__file__).parents[1] / "web/surface.js").read_text().replace('import * as THREE from "three";', "")
    ask = f"""import fs from "node:fs";
const points = await unpack(new Blob([fs.readFileSync({str(tmp_path / "v.bin")!r})]), {V.shape[1]});
process.stdout.write(new Uint8Array(points.buffer));"""
    got = subprocess.run(["node", "--input-type=module"], input=(page + ask).encode(), capture_output=True, check=True).stdout
    np.testing.assert_array_equal(np.frombuffer(got, "<i2").reshape(4, 3, 9).transpose(0, 2, 1), V)


def test_the_surface_follows_the_joints():
    J, _ = _filmed()
    V = _skin(J)
    where = surface.attach(V, J)
    np.testing.assert_allclose(surface.carry(V, J, J + [0.3, -0.1, 0.2], where), V + [0.3, -0.1, 0.2], atol=1e-9)
    bent = J.copy()
    bent[:, [S.L_ANKLE, S.L_FOOT]] += [0, 0, 0.05]                      # 左の足首だけ動かす
    moved = np.abs(surface.carry(V, J, bent, where) - V).max(axis=(0, 2))
    left = np.isin(where[0], [surface.BONES.index(b) for b in ((S.L_KNEE, S.L_ANKLE), (S.L_ANKLE, S.L_FOOT))])
    assert moved[left].max() == pytest.approx(0.05) and moved[~left].max() == 0


def test_the_shoe_turns_with_the_foot():
    """向きを直した足の表面が、形を変えずに、足首を軸に付いてくること。"""
    J, _ = _filmed()
    V, turned = _skin(J), J.copy()
    where, a, d = surface.attach(V, J), J[:, S.L_ANKLE], J[:, S.L_FOOT] - J[:, S.L_ANKLE]
    turned[:, S.L_FOOT] = a + np.c_[-d[:, 2], d[:, 1], d[:, 0]]         # 上から見て90°
    out, foot = surface.carry(V, J, turned, where), where[0] == surface.BONES.index((S.L_ANKLE, S.L_FOOT))
    was, now = (X[:, foot] - a[:, None] for X in (V, out))
    np.testing.assert_allclose(now, np.stack([-was[..., 2], was[..., 1], was[..., 0]], -1), atol=1e-9)
    other = np.isin(where[0], [surface.BONES.index(b) for b in ((S.L_ANKLE, S.L_FOOT), (S.L_KNEE, S.L_ANKLE))], invert=True)
    np.testing.assert_allclose(out[:, other], V[:, other], atol=1e-9)


def _turned(J, joint, below, degrees):
    """joint から先（below）を、縦の軸のまわりに回す。"""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    out, at = J.copy(), J[:, [joint]]
    out[:, below] = at + (J[:, below] - at) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T
    return out


def test_the_box_fits_the_surface_seen_in_the_picture():
    """GVHMR に渡す枠。体の表面を映像に戻したものを、余白だけ残して囲み、画面からはみ出さないこと。"""
    J, _ = _filmed()
    f, size = focal_px(1920, 1080, 24), (1920, 1080)
    V = np.concatenate([J, J + [0.05, 0.05, 0.05], J - [0.05, 0.05, 0.05]], axis=1)
    seen = V[..., :2] / V[..., 2:] * f + [960, 540]
    box = surface.outline(V, f, size)
    tall = np.ptp(seen[..., 1], axis=1)
    room = np.c_[seen.min(1) - box[:, :2], box[:, 2:] - seen.max(1)] / tall[:, None]
    assert np.median(np.abs(room - surface.MARGIN)) < 0.003 and np.abs(room - surface.MARGIN).max() < 0.05
    huge = surface.outline(V * [9, 9, 1], f, size)
    assert huge.min() == 0 and huge[:, 2].max() <= 1920 and huge[:, 3].max() == 1080


def test_the_whole_surface_moves_to_the_new_joints():
    """体ごと動かしても、体の向きを変えても、表面の形は変わらないこと。"""
    J, _ = _filmed()
    V = _skin(J)
    np.testing.assert_allclose(surface.drape(V, J, J + [0.3, -0.1, 0.2]), V + [0.3, -0.1, 0.2], atol=1e-9)
    everything = list(range(24))
    now = _turned(np.concatenate([J, V], axis=1), S.PELVIS, slice(None), 25)
    got = surface.drape(V, J, now[:, everything])
    away = np.linalg.norm(got - now[:, 24:], axis=-1)
    assert np.median(away) < 0.005 and away.max() < 0.03


@pytest.mark.parametrize("joint, below", [(S.R_ELBOW, [S.R_WRIST, S.R_HAND]), (S.L_KNEE, [S.L_ANKLE, S.L_FOOT])])
def test_a_limb_turns_without_getting_thinner(joint, below):
    """奥行きを直すと、腕や脚の向きが変わる。ずらすだけでは、太さが細る。"""
    J, _ = _filmed()
    moved, V = _turned(J, joint, below, 40), _skin(J)

    def thick(joints, surface_):
        """その骨の真ん中あたりの点から、骨までの距離。"""
        a, b = joints[:, joint], joints[:, below[0]]
        axis = ((b - a) / np.linalg.norm(b - a, axis=1, keepdims=True))[:, None]
        v = surface_.reshape(len(J), len(surface.BONES), 4, 8, 3)[:, surface.BONES.index((joint, below[0])), :, 3:5]
        v = v.reshape(len(J), 8, 3) - a[:, None]
        return np.linalg.norm(v - (v * axis).sum(-1, keepdims=True) * axis, axis=-1)
    np.testing.assert_allclose(thick(moved, surface.drape(V, J, moved)), thick(J, V), atol=0.003)


def test_the_surface_of_one_method_is_put_on_the_joints_of_both():
    """表面は SAM 3D Body、関節は組み合わせたもの。足が止まっているかは、表面のほうの関節で見る。"""
    J, _ = _filmed()
    rng = np.random.default_rng(0)
    shaky = J * (1 + rng.normal(0, 0.01, (len(J), 1, 1)) + rng.normal(0, 0.003, (len(J), 24, 1)))
    held = surface.hold_feet(J, _skin(shaky), FPS, body=shaky)
    middle = held["vertices"].reshape(len(J), len(surface.BONES), 4, 8, 3).mean(2)[:, :, 4]      # 骨ごとの、真ん中の輪の中心
    a, b = (held["joints"][:, [bone[k] for bone in surface.BONES]] for k in (0, 1))
    off = np.linalg.norm(middle - (a * 3 / 7 + b * 4 / 7), axis=-1)
    limbs = [i for i, bone in enumerate(surface.BONES) if bone[0] in (S.L_HIP, S.R_HIP, S.L_KNEE, S.R_KNEE, S.L_SHOULDER,
                                                                      S.R_SHOULDER, S.L_ELBOW, S.R_ELBOW)]
    assert np.median(off, axis=0).max() < 0.02 and np.percentile(off[:, limbs], 95) < 0.02
    assert [r[0] for r in held["runs"]] == [r[0] for r in still_feet(J, FPS)]


def test_floor_slope_needs_feet_at_different_depths():
    """体の大きさの推定がクリップごとに違っても、傾きは同じ。奥行きが足りなければ直さない。"""
    z = np.array([4.0, 5, 6])
    clips = [np.c_[0 * z, tall + 0.1 * z, z] for tall in (1.0, 1.3)]
    assert surface.floor_slope(clips) == pytest.approx(0.1)
    assert surface.floor_slope([c[:1] for c in clips]) == surface.floor_slope([]) == surface.floor_slope(clips, axis=0) == 0


def test_smoothing_keeps_the_arc_of_the_swing():
    t = np.arange(40) / FPS
    arc = np.c_[t ** 2, 3 * t, 1 - t]
    np.testing.assert_allclose(surface.smooth_pose(arc, FPS), arc, atol=1e-9)
    noisy = arc + np.random.default_rng(0).normal(0, 0.01, arc.shape)
    assert np.std(surface.smooth_pose(noisy, FPS) - arc) < 0.7 * 0.01
    np.testing.assert_array_equal(surface.smooth_pose(noisy, 30.0), noisy)


# -- 並べる -------------------------------------------------------------------
def _clip(camera="side_right", run=0.0, stop=True):
    """打点まで run [m] 走ってくる1本。stop でなければ、そのまま走り抜ける。"""
    J, T = _filmed(camera=camera)
    c = round(T["contact"] * FPS)
    way = (np.arange(len(J)) - c) * run / c
    J = J + (np.minimum(way, 0) if stop else way)[:, None, None] * [1, 0, 0]
    held = surface.hold_feet(J, _skin(J), FPS)
    return {"joints": J, "size": (1920, 1080), "focal": focal_px(1920, 1080), "held": held}, {"takeback": c - 12, "contact": c, "finish": c + 20}


@pytest.mark.parametrize("camera, net", [("side_right", 1), ("side_left", -1)])
def test_the_net_is_on_the_side_the_hand_swings_to(camera, net):
    clip, ph = _clip(camera)
    c, J = ph["contact"], clip["joints"]
    assert np.sign(J[c, S.R_WRIST, 0] - J[c, S.PELVIS, 0]) == net
    assert C.toward("side", J, ph["takeback"], c, True) == net
    ways = dict(C.viewpoints("side", net, "ネット側"))
    assert ways["ネット側"] == [net, 0, 0] and ways["後ろ"] == [-net, 0, 0]
    assert next(iter(ways.values())) == [0, 0, 1]                       # 1つ目は、撮ったカメラから見た向き


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("kind", ["forehand", "backhand"])
def test_a_video_from_behind_is_told_from_one_from_the_front(kind, hand):
    """打つ側が、後ろから見れば画面の右、前からなら左に来る（右利きのフォア）。"""
    ways = {}
    for camera in ("behind", "front"):
        J, T = _filmed(kind=kind, hand=hand, camera=camera)
        c = round(T["contact"] * FPS)
        ways[camera] = C.toward(camera, J, c - 12, c, hand == "right")
    assert ways["behind"] == -ways["front"] == (1 if (kind == "forehand") == (hand == "right") else -1)


def test_a_serve_gets_more_room_above_the_head():
    clip, ph = _clip()
    (x, y, w, h), thumb, scale = C.windows(clip, ph["contact"])
    (x2, y2, w2, h2), thumb2, _ = C.windows(clip, ph["contact"], above=3.1)
    assert (x2, w2) == (x, w) and y2 + h2 == pytest.approx(y + h, abs=2)     # 幅と、床の位置は変わらない
    assert (h2 - h) / scale == pytest.approx(3.1 - C.ABOVE, abs=0.02)
    assert (thumb2[3] - thumb[3]) / scale == pytest.approx(C.THUMB_ABOVE * (3.1 - C.ABOVE), abs=0.02)


@pytest.mark.parametrize("run", [0.0, 1.5, 3.0])
def test_the_video_window_moves_only_as_far_as_it_must(run):
    """腰を真ん中に置く。走り込んで枠から出るときだけ、決めた幅の中でずらす。"""
    clip, ph = _clip(run=run)
    (x, y, w, h), _, scale = C.windows(clip, ph["contact"])
    seen = C.on_video(clip)
    off = (seen[ph["contact"], S.PELVIS, 0] - (x + w / 2)) / scale
    assert w / scale == pytest.approx(2 * C.VIDEO_HALF, abs=0.02) and h / scale == pytest.approx(C.BELOW + C.ABOVE, abs=0.02)
    if run == 0:
        assert abs(off) < 0.02
    elif run == 1.5:
        assert 0.05 < off < C.SHIFT and x <= seen[..., 0].min() - 0.08 * scale
    else:
        assert off == pytest.approx(C.SHIFT, abs=0.02)


def test_a_wide_reference_gets_the_same_window_and_a_narrow_one_is_left_as_it_is():
    """横長のお手本を元の幅のまま出すと、その画面だけが大きくなり、生徒の画面が小さくなる。"""
    clip, ph = _clip()
    assert C.windows(clip, ph["contact"], whole=True) == C.windows(clip, ph["contact"])
    narrow = {**clip, "size": (608, 1080)}                               # 同じ映像の、真ん中だけ
    (x, _, w, _), _, scale = C.windows(narrow, ph["contact"], whole=True)
    assert (x, w) == (0, 608) and w / scale < 2 * C.VIDEO_HALF


def test_the_body_lands_on_the_picture_with_the_lens_it_was_made_with():
    """24mm で復元したものを既定のレンズで戻すと、映像の枠が人から外れる。"""
    clip, ph = _clip()
    near = {**clip, "focal": focal_px(1920, 1080, 24)}
    (_, _, w, _), _, scale = C.windows(near, ph["contact"])
    assert w / scale == pytest.approx(2 * C.VIDEO_HALF, abs=0.02)
    a, b = (np.ptp(C.on_video(c)[ph["contact"], :, 1]) for c in (near, clip))
    assert a / b == pytest.approx(24 / np.hypot(36, 24))


def test_a_player_who_never_stops_can_still_be_shown():
    """着いた足が無くても、床の高さを決めて作れること。"""
    clip, ph = _clip(run=3.0, stop=False)
    assert not clip["held"]["runs"]
    (_, y, _, h), _, scale = C.windows(clip, ph["contact"])
    lowest = C.on_video(clip)[ph["contact"], [S.L_FOOT, S.R_FOOT], 1].max()
    assert (y + h - lowest) / scale == pytest.approx(C.BELOW, abs=0.06)
    _, V = surface.place(clip["held"], 0.0, 0.0, 6.0)
    assert np.median(V[..., 1].min(1)) == pytest.approx(0, abs=1e-6)


# -- マウンド（傾いた地面）での投球 ----------------------------------------------------
PITCH = domains.get("baseball_pitch")


def _pitch(hand="right", slope=0.12):
    """横から撮った1球。(1本ぶんの復元, 答え, 捕手が画面の右なら 1)"""
    J, T = filmed_pitch(hand, fps=FPS, slope=slope)
    held = surface.hold_feet(J, _skin(J), FPS)
    way = C.toward("side", J, T["lift"], T["release"], hand == "right")
    down = partial(PITCH.on_the_ground, T["throwing_side"], T)
    return {"joints": J, "size": (1920, 1080), "focal": focal_px(1920, 1080), "held": C.planted(held, down)}, T, way, held


@pytest.mark.parametrize("hand, home", [("right", 1), ("left", -1)])
def test_the_leg_held_up_is_not_taken_for_a_foot_on_the_ground(hand, home):
    """上げた足が映像の上で止まっていても、床の高さと傾きに使わないこと。投げたあとの軸足も、浮いているかもしれないので使わない。"""
    clip, T, way, before = _pitch(hand)
    lead, pivot = (0, 1) if hand == "right" else (1, 0)
    when = lambda held, leg: [("前" if (a + b) / 2 < T["lift"] else "後" if a > T["foot_contact"] - 5 else "上") for k, a, b in held["runs"] if k == leg]
    assert way == home and when(before, lead) == ["前", "上", "後"] and when(before, pivot) == ["上", "後"]
    assert when(clip["held"], lead) == ["前", "後"] and when(clip["held"], pivot) == ["上"]            # 軸足は、投げるまでずっと着いている
    assert len(clip["held"]["runs"]) == len(clip["held"]["spots"]) == 3


@pytest.mark.parametrize("slope", [0.0, 0.12, 0.2])
@pytest.mark.parametrize("hand", ["right", "left"])
def test_the_mound_is_tilted_and_the_body_is_not(hand, slope):
    """床を平らにすると、体のほうが傾いて見える。床を、足を置いた場所に合わせて傾けること。"""
    clip, T, way, _ = _pitch(hand, slope)
    camera, down = C.ground([clip], [way], True)
    assert down == pytest.approx(slope, abs=0.01) and camera == 0
    assert C.ground([clip], [way], False)[1] == 0
    r, held = T["release"], clip["held"]
    x, z = held["joints"][r, S.PELVIS, [0, 2]]
    level = surface.standing(held, r)[0] - x
    J, V = surface.place(held, camera, x, z, -down * way, level)
    for leg, a, b in held["runs"]:
        toe = V[a:b, held["where"][0] == surface.BONES.index(S.LEGS[leg][2:])]
        assert np.abs((toe[..., 1] + down * way * (toe[..., 0] - level)).min(1)).max() < 0.015            # 傾いた床に、ちょうど乗っている
    trunk = lambda X: X[r, S.NECK] - X[r, S.PELVIS]
    np.testing.assert_allclose(trunk(J), trunk(held["joints"]) * [1, -1, -1], atol=1e-6)


def test_the_floor_is_measured_under_the_foot_that_stands():
    clip, T, *_ = _pitch(slope=0.2)
    held, height = clip["held"], lambda f: surface.standing(clip["held"], f)[1]
    assert height(T["release"]) - height(5) == pytest.approx(0.2 * T["stride_cm"] / 100, abs=0.03)       # 前足は、軸足より低いところに着く
    assert surface.standing({**held, "runs": [], "spots": held["spots"][:0]}, 5)[1] == held["vertices"][5][:, 1].max()


@pytest.mark.parametrize("box", [[100, 50, 400, 300], [-60, -40, 400, 300], [500, 300, 400, 300]])
def test_a_window_outside_the_picture_is_filled_with_black(box):
    size = (640, 480)
    pw, ph, left, top, w, h, x, y = map(int, re.fullmatch(
        r"pad=(\d+):(\d+):(\d+):(\d+):color=0x101513,crop=(\d+):(\d+):(\d+):(\d+)", C.crop(box, size)).groups())
    assert [x - left, y - top, w, h] == box
    assert 0 <= x and 0 <= y and x + w <= pw and y + h <= ph and pw >= size[0] + left and ph >= size[1] + top


# -- お手本の動画を、撮ったときの速さに戻す ----------------------------------------------
def _write_video(path, frames, fps=30):
    F, h, w = frames.shape[:3]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray" if frames.ndim == 3 else "rgb24",
                    "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], input=frames.tobytes(), check=True)


def _moving(n):
    """四角が毎コマ動く、n 枚の絵。"""
    F = np.full((n, 96, 96), 40, np.uint8)
    for i in range(n):
        F[i, 30:60, 3 * i:3 * i + 25] = 230
    return F


@pytest.mark.parametrize("first", [4, 2])
def test_slow_motion_made_by_repeating_pictures_is_undone(tmp_path, first):
    """4枚ずつ並べた動画から、違う絵を1枚ずつ、順番どおりに取り出すこと。始まりが途中からでも。"""
    real, slow = _moving(20), tmp_path / "slow.mp4"
    _write_video(slow, np.repeat(real, 4, axis=0)[4 - first:])
    at, fps = R.pictures(slow, 30, 0, None, None, None)
    got = R._read(slow, at, (96, 96), gray=True)
    assert fps == 30 and len(at) == 20 and np.abs(got.astype(int) - real).mean(axis=(1, 2)).max() < 5


@pytest.mark.parametrize("shot, step", [(None, 1), (60, 1), (120, 2), (240, 4)])
def test_high_speed_video_is_thinned_out_around_the_contact(tmp_path, shot, step):
    """1秒60枚前後に間引き、打点のコマは必ず残す。普通の速さの動画は、1枚も減らさない。"""
    video = tmp_path / "real.mp4"
    _write_video(video, _moving(24))
    at, fps = R.pictures(video, 30, 0, None, 11 / 30, shot)
    assert set(np.diff(at)) == {step} and 11 in at and at[0] < step and at[-1] >= 24 - step
    assert fps == (shot or 30) / step
    part, _ = R.pictures(video, 30, 5 / 30, 15 / 30, 11 / 30, shot)
    assert set(part) == {i for i in at if 5 <= i <= 15}
    with pytest.raises(SystemExit, match="コマがありません"):
        R.pictures(video, 30, 5, 6, None, shot)


# -- お手本の動画の、カメラの動きを止める ----------------------------------------------
SIZE, FAR = (640, 480), 48.0                        # 元の絵の大きさと、撮ったレンズ [mm]


@pytest.fixture(scope="module")
def panned():
    """カメラの向きを変えながら撮った 24 枚。背景は動かず、手前を人の代わりの四角が横切る。(絵, コマごとの向き)"""
    rng, wide = np.random.default_rng(0), 1500
    noise = [Image.fromarray(rng.integers(40, 216, (n, n), np.uint8)).resize((wide, wide), Image.Resampling.BICUBIC) for n in (40, 130, 400)]
    world, f = Image.fromarray(np.mean([np.asarray(n, float) for n in noise], 0).astype(np.uint8)), focal_px(*SIZE, FAR)
    s = np.linspace(-1, 1, 24)
    turns = np.c_[0.06 * np.sin(2 * s), 0.16 * s, 0.01 * s ** 2]
    F = np.stack([np.asarray(R.warp(world, R.lens_matrix(f, (wide, wide)) @ R.rotation(w).T @ np.linalg.inv(R.lens_matrix(f, SIZE)), SIZE)) for w in turns])
    man = np.asarray(noise[2])[:200, :90]
    for i in range(len(F)):
        F[i, 200:400, 60 + 18 * i:150 + 18 * i] = man[:, :]
    return F, turns


def test_the_camera_is_followed_and_its_lens_is_found(panned):
    F, turns = panned
    way = R.follow_camera(F)
    assert way["seen"] and np.median(way["left"]) < 0.3
    assert way["focal"] / focal_px(*SIZE, 1) == pytest.approx(FAR, rel=0.12)
    middle = int(np.linalg.norm(way["turns"], axis=1).argmin())                         # 基準のコマ
    for w, real in zip(way["turns"], turns):
        ray = np.array([[x, y, 1] for x in (-0.3, 0, 0.3) for y in (-0.2, 0, 0.2)])     # 基準のコマの、画面のあちこち
        a, b = ray @ R.rotation(w).T, ray @ (R.rotation(real) @ R.rotation(turns[middle]).T).T
        assert np.abs(a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:]).max() < 0.012


def test_a_camera_on_a_tripod_is_left_alone(panned):
    F, _ = panned
    still = np.repeat(F[:1], 12, axis=0)
    for i in range(12):
        still[i, 200:400, 20 * i:20 * i + 80] = 90                                      # 人だけが動く
    assert R.follow_camera(still) is None


def test_a_camera_that_cannot_be_followed_is_refused(panned):
    """途中で場面が変わる動画など。間違ったまま止めると、体のほうが流れて見える。"""
    F = panned[0]
    with pytest.raises(SystemExit, match="止められません"):
        R.follow_camera(np.concatenate([F[:12], F[12:, ::-1, ::-1]]))


def test_the_background_stays_still_and_the_player_is_not_left_behind(tmp_path, monkeypatch, panned):
    """撮った動画から、止まった背景の前を人だけが動く動画ができること。カメラが向いていなかったところにも、人の残像が無いこと。"""
    F, turns = panned
    video, out = tmp_path / "pan.mp4", tmp_path / "out" / "still.mp4"
    _write_video(video, F)
    names = {"neck": (0, -60), "root": (0, 20), "l_ankle": (-20, 90), "r_ankle": (20, 90), "nose": (0, -85), "l_hip": (-15, 20), "r_hip": (15, 20)}
    people = np.full((len(F), len(R.IX), 2), np.nan)
    for i in range(len(F)):
        for name, d in names.items():
            people[i, R.IX[name]] = np.array([105 + 18 * i, 300]) + d
    monkeypatch.setattr(R, "read_poses", lambda v: {"frames": [{"t": i / 30} for i in range(len(F))]})
    monkeypatch.setattr(R, "follow", lambda frames, wait: people)
    r = R.ready(video, out, contact=0.5)
    assert r["still"] and r["left"] < 1 and (r["frames"], r["fps"], r["contact"], round(r["slow"], 3)) == (24, 30, 0.5, 1)
    assert r["size"][0] > SIZE[0] and r["guess"] == pytest.approx(FAR, rel=0.12)
    assert focal_px(*r["size"], r["lens"]) == pytest.approx(focal_px(*SIZE, r["guess"]))        # 広げた絵でも、1° は同じ画素数
    G = R._read(out, list(range(24)), r["size"], gray=True).astype(int)
    x, y = r["size"][0] // 2, r["size"][1] // 2
    top = G[:, y - 180:y - 80, x - 250:x + 250]                                          # 人の頭より上
    assert np.abs(top - np.median(top, 0)).mean() < 4 < 15 < np.abs(F[:, 60:160, 70:570].astype(int) - np.median(F[:, 60:160, 70:570], 0)).mean()
    assert R.about(out) == (30, r["size"])
