"""競技に依存しない計測の土台: 重心、骨格の変換、表示用の足留め。"""

from __future__ import annotations

import json

import numpy as np

import analysis
from core import Kinematics, compute_com, detect_up_axis
from core.anchor import anchor_feet
from core.convert import SMPL24_FROM_MHR70, mhr70_to_smpl24, verify_mhr_names
from tests.synth import synth_pitch, synth_serve, synth_standing


def test_com_derived_from_joints_is_anatomical():
    """関節から導出した重心が身長の約半分に来る（移動が忠実かの確認）。"""
    joints, _ = synth_serve(fps=30.0)
    com = compute_com(joints)
    up_ax, up_sign = detect_up_axis(joints)
    h = com[:, up_ax] * up_sign
    assert 0.5 < h.min() < 1.5
    assert up_ax == 1 and up_sign == 1.0


# --------------------------------------------------------------------------
# MHR(SAM 3D Body) → SMPL24
# --------------------------------------------------------------------------
def test_mhr_mapping_is_shaped_and_derives_missing_joints():
    """MHR-70 → SMPL24。**骨盤と脊椎は MHR に無いので導出している。**

    単なる並べ替えではないので、導出のしかたを固定する。
    ここがずれると重心（体幹が全体の49.7%）と体幹の傾きが黙って狂う。
    """
    J = np.arange(3 * 308 * 3, dtype=float).reshape(3, 308, 3)
    out = mhr70_to_smpl24(J)
    assert out.shape == (3, 24, 3)
    assert np.allclose(out[:, 0], (J[:, 9] + J[:, 10]) / 2)      # 骨盤
    assert np.allclose(out[:, 15], (J[:, 3] + J[:, 4]) / 2)      # 頭=両耳の中点
    assert np.allclose(out[:, 6], (out[:, 0] + out[:, 12]) / 2)  # 脊椎2
    assert np.allclose(out[:, 20], J[:, 62])                     # 左手首
    assert np.allclose(out[:, 21], J[:, 41])                     # 右手首


def test_mhr_mapping_checks_itself_against_upstream_names():
    """上流が並びを変えたら気付けること。

    取り違えても**それらしい数字が出てしまう**ので、照合は必須。
    実際 backend/reconstruct_sam3d.py は推論前にこれを通し、
    食い違ったら止まる。
    """
    names = ["x"] * 70
    for label, i in SMPL24_FROM_MHR70:
        if i is not None:
            names[i] = label
    for i, nm in ((9, "left-hip"), (10, "right-hip"), (69, "neck"),
                  (3, "left-ear"), (4, "right-ear")):
        names[i] = nm
    assert verify_mhr_names(names) == []
    names[41] = "left-wrist"            # 左右を取り違える
    assert any("41" in b for b in verify_mhr_names(names))


# --------------------------------------------------------------------------
# 接地足の固定（単一画像モデルの並進のゆらぎ）
# --------------------------------------------------------------------------
def test_anchor_removes_translation_jitter_but_keeps_pose():
    """立っているだけの人に並進ノイズを足しても、足が滑らず、姿勢は変わらないこと。"""
    rng = np.random.default_rng(1)
    J = synth_standing(np.zeros((60, 3)))
    noisy = J + rng.normal(scale=0.03, size=(60, 1, 3))      # 体全体が毎フレーム 3cm 揺れる
    fixed, d = anchor_feet(noisy)
    assert d["slide_before_m"] > 1.0
    assert d["slide_after_m"] < 0.02, d
    # 姿勢（関節角）は保たれる
    a, b = Kinematics(noisy, 30.0), Kinematics(fixed, 30.0)
    assert np.allclose(a.knee_angles(), b.knee_angles(), atol=1.5)
    assert np.allclose(a.trunk_lean(), b.trunk_lean(), atol=0.5)


def test_anchor_keeps_a_real_stride():
    """踏み出しは残ること。接地足に対するもう片方の足の移動が踏み出し幅。"""
    J, lift, contact, release, fps = synth_pitch()
    fixed, _ = anchor_feet(J)
    m_raw, _ = analysis.analyze(J, fps, "baseball_pitch")
    m_fix, _ = analysis.analyze(fixed, fps, "baseball_pitch")
    assert abs(m_fix["stride_m"] - m_raw["stride_m"]) < 0.05
    assert abs(m_fix["phases"]["release"] - m_raw["phases"]["release"]) <= 1


def test_display_anchor_cannot_deform_any_bone():
    """表示用の足留め（並進のみ）は骨盤相対の姿勢を一切変えない。"""
    J, _ = synth_serve(fps=30)
    rng = np.random.default_rng(4)
    J = J + rng.normal(0, .015, J.shape)
    anchored, _ = anchor_feet(J)
    np.testing.assert_allclose(anchored - anchored[:, 0:1], J - J[:, 0:1], atol=1e-12)


def test_display_anchor_cannot_change_measurements():
    """足留めの有無で計測値と計測用関節列は変わらない（表示だけの処理）。"""
    J, _ = synth_serve(fps=30)
    a = analysis.analyze_json(J, 30, "golf_swing", anchor=False)
    b = analysis.analyze_json(J, 30, "golf_swing", anchor=True)
    assert json.dumps(a["metrics"], sort_keys=True) == json.dumps(b["metrics"], sort_keys=True)
    assert a["measurement_joints"] == b["measurement_joints"]
