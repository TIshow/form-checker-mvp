"""競技に依存しない計測の土台: 重心と、骨格の変換。"""

from __future__ import annotations

import numpy as np
import pytest

from core import Kinematics, compute_com, detect_up_axis
from core.convert import SMPL24_FROM_MHR70, mhr70_to_smpl24, verify_mhr_names
from tests.synth import synth_pitch, synth_serve


def test_com_derived_from_joints_is_anatomical():
    """関節から導出した重心が身長の約半分に来る（移動が忠実かの確認）。"""
    joints, _ = synth_serve(fps=30.0)
    com = compute_com(joints)
    up_ax, up_sign = detect_up_axis(joints)
    h = com[:, up_ax] * up_sign
    assert 0.5 < h.min() < 1.5
    assert up_ax == 1 and up_sign == 1.0


def test_stature_does_not_depend_on_the_posture():
    """足を上げていても、前へ倒れていても、身長は同じ。頭の関節の高さより、頭のてっぺんと足の裏の分だけ高い。"""
    J, T = synth_pitch()
    whole = Kinematics(J).stature()
    assert whole == pytest.approx(1.14 * (0.45 + 0.45 + 0.68), abs=0.01)
    for part in (J[:5], J[T["lift"] - 3:T["lift"] + 3], J[T["release"]:]):
        assert Kinematics(part).stature() == pytest.approx(whole, abs=0.01)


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
