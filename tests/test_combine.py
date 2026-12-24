"""GVHMR と SAM 3D Body を組み合わせる計算と、レンズ、ならし方。"""
import numpy as np
import pytest

from core import skeleton as S
from core.combine import combine
from core.filter import lowpass
from core.geometry import focal_px
from tests.synth import synth_stroke

FPS = 60.0


def _two_views(camera="side_right"):
    """同じ1本を、2つの手法がどう外すか。(正解, GVHMR の役, SAM 3D Body の役)。正解は 6m 先。"""
    J, T = synth_stroke(camera=camera)
    J, rng = J - J[0, S.PELVIS] + [0, 0, 6], np.random.default_rng(0)
    F = len(J)
    # 滑らかだが、体が 6% 大きく、手足が画面の上でずれている
    drift = np.zeros((F, 24, 3))
    drift[..., :2] = rng.normal(0, 0.05, (24, 2))
    root = J[:, [S.PELVIS]]
    gvhmr = (J - root + drift) * 1.06 + root * 1.06
    # 画面の上では正しいが、体全体の奥行きと、関節ごとの奥行きが、1コマごとに揺れる
    sam3d = J * (1 + rng.normal(0, 0.01, (F, 1, 1)) + rng.normal(0, 0.006, (F, 24, 1)))
    return J, gvhmr, sam3d, T


def _seen(J):
    """映像の上の位置を、6m 先での長さ [m] にしたもの。"""
    return J[..., :2] / J[..., 2:] * 6


def _depth(J):
    """腰から見た奥行き。"""
    return J[..., 2] - J[:, [S.PELVIS], 2]


@pytest.mark.parametrize("camera", ["side_right", "side_left", "behind"])
def test_the_picture_comes_from_one_and_the_depth_from_the_other(camera):
    true, gvhmr, sam3d, _ = _two_views(camera)
    out = combine(gvhmr, sam3d, FPS)
    off = lambda x, y: np.median(np.linalg.norm(_seen(x) - _seen(y), axis=-1)[:, 1:])
    assert off(out, true) < 0.01 < 0.04 < off(gvhmr, true)
    wrong = lambda x: np.sqrt(np.mean((_depth(x) - _depth(true)) ** 2))
    assert wrong(out) < 0.5 * wrong(sam3d)
    shake = lambda x: np.median(np.linalg.norm(np.diff(x, 2, axis=0), axis=-1))
    assert shake(out) < 0.1 * shake(sam3d)


def test_bones_keep_their_length_and_the_swing_keeps_its_reach():
    true, gvhmr, sam3d, T = _two_views()
    out, c = combine(gvhmr, sam3d, FPS), round(T["contact"] * FPS)
    bones = lambda x: np.linalg.norm(x[:, 1:] - x[:, S.PARENTS[1:]], axis=-1)
    assert np.percentile(np.abs(bones(out) - bones(true)), 95) < 0.03
    reach = lambda x: x[c, S.R_WRIST, 0] - x[c, S.PELVIS, 0]
    assert reach(out) == pytest.approx(reach(true), abs=0.03)           # 振っている手を、ならしすぎていない


def test_the_two_must_cover_the_same_frames():
    _, gvhmr, sam3d, _ = _two_views()
    with pytest.raises(ValueError, match="コマ数"):
        combine(gvhmr[:-1], sam3d, FPS)


def test_the_lens_sets_how_far_away_the_player_is():
    assert focal_px(1920, 1080) == pytest.approx(np.hypot(1920, 1080))
    assert focal_px(1920, 1080, 24) == focal_px(1080, 1920, 24) == pytest.approx(1222, abs=1)
    assert focal_px(1920, 1080, 48) == pytest.approx(2 * focal_px(1920, 1080, 24))


def test_smoothing_does_not_pull_in_the_ends_of_a_clip():
    line = np.outer(np.arange(50.0), [1, -2, 0.5])
    np.testing.assert_allclose(lowpass(line, 0.05, FPS), line, atol=1e-9)
    np.testing.assert_allclose(lowpass(line[:4], 0.05, FPS), line[:4], atol=1e-9)       # 幅より短いクリップ
    noisy = line + np.random.default_rng(0).normal(0, 1, line.shape)
    assert np.std(lowpass(noisy, 0.05, FPS) - line) < 0.4
