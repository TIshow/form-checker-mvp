"""本人の骨格と、関節の角度から位置を出す計算。"""
import numpy as np
import pytest

from core import skeleton as S
from core.body import LIMBS, REST, fit, place
from core.geometry import rotation
from tests.synth import synth_stroke

MIRROR = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22]


def _lengths(J):
    return np.linalg.norm(J[..., 1:, :] - J[..., list(S.PARENTS[1:]), :], axis=-1)


def test_the_average_body_stands_with_its_left_on_plus_x():
    """x が本人の左、y が上、z が前。ここを取り違えると、体が左右や前後に裏返る。"""
    assert np.array_equal(REST, REST[MIRROR] * [-1, 1, 1])
    assert REST[S.L_SHOULDER, 0] > 0 > REST[S.R_SHOULDER, 0]
    assert REST[S.HEAD, 1] > REST[S.PELVIS, 1] > REST[S.L_KNEE, 1] > REST[S.L_FOOT, 1]
    assert REST[S.L_FOOT, 2] > REST[S.L_ANKLE, 2]


def test_the_limbs_take_the_length_of_the_person_and_the_rest_follows():
    """手足は本人の長さ（左右は平均）。ほかの骨は、手足の比の中央値で伸び縮みする。揺れたコマがあっても変わらない。"""
    J = np.repeat(REST[None], 9, 0)
    stretch = np.ones(24)
    stretch[LIMBS] = np.array([[1.30, 1.10], [1.0, 1.0], [0.9, 0.9], [1.1, 1.1]])      # もも・すね・上腕・前腕の、左と右
    for j in range(1, 24):
        J[:, j] = J[:, S.PARENTS[j]] + (REST[j] - REST[S.PARENTS[j]]) * stretch[j]
    J[0] *= 3
    got = _lengths(fit(J)) / _lengths(REST)
    want = np.full(23, np.median([1.2, 1.0, 0.9, 1.1]))
    want[LIMBS - 1] = np.array([1.2, 1.0, 0.9, 1.1])[:, None]
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_the_size_does_not_depend_on_where_or_how_the_person_moves():
    J, _ = synth_stroke()
    assert _lengths(fit(J)) == pytest.approx(_lengths(fit(J @ rotation(np.array([0.3, 1.0, -0.2])) + [1, 2, 6])))


def test_angles_become_positions():
    """体の向きと、左ひじの曲げ。曲げた関節より先だけが動き、骨の長さは変わらないこと。"""
    turns = np.zeros((3, 22, 3))
    turns[1, S.L_ELBOW] = [0, np.pi / 2, 0]                         # 左の前腕を、y の軸のまわりに90°
    turns[2, S.PELVIS] = [np.pi, 0, 0]                              # 体全体を、x の軸のまわりに180°（カメラの座標で立つ向き）
    root = np.array([[0, 0, 0], [0, 0, 0], [1.0, 2, 6]])
    J = place(turns, root, REST)
    np.testing.assert_allclose(J[0], REST, atol=1e-9)
    moved = np.abs(J[1] - REST).max(1) > 1e-9
    assert set(np.flatnonzero(moved)) == {S.L_WRIST, S.L_HAND}
    x, y, z = REST[S.L_WRIST] - REST[S.L_ELBOW]
    np.testing.assert_allclose(J[1, S.L_WRIST] - REST[S.L_ELBOW], [z, y, -x], atol=1e-9)
    at = REST[S.PELVIS]
    np.testing.assert_allclose(J[2], (REST - at) * [1, -1, -1] + at + root[2], atol=1e-9)
    np.testing.assert_allclose(_lengths(J), [_lengths(REST)] * 3)


def test_bends_add_up_along_the_chain():
    """背骨・肩・ひじを続けて曲げると、手首はその全部の回転を受ける。GVHMR と同じ掛け順であること。"""
    rng = np.random.default_rng(0)
    turns = rng.normal(0, 0.4, (2, 22, 3))
    J = place(turns, np.zeros((2, 3)), REST)
    chain = [S.PELVIS, S.SPINE1, S.SPINE2, S.SPINE3, S.L_COLLAR, S.L_SHOULDER, S.L_ELBOW, S.L_WRIST, S.L_HAND]
    for f in range(2):
        R, at = np.eye(3), REST[S.PELVIS]
        for a, b in zip(chain, chain[1:]):
            R = R @ rotation(turns[f, a])
            at = at + R @ (REST[b] - REST[a])
        np.testing.assert_allclose(J[f, S.L_HAND], at, atol=1e-9)
