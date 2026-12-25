"""人の骨格。GVHMR が返す関節の角度を、24関節の位置に直す。

GVHMR が推測するのは、関節の角度。位置に直すには、基準の姿勢（立って両腕を横に広げた形）での関節の並びが要る。
公式の手順は、人体モデル SMPL-X で本人の体を作ってから位置を出すが、そのモデルを商用で使うには別の契約が要る。
そこで、平均の体の関節の位置（下の `REST`）だけを使い、本人の SAM 3D Body の結果に合わせて伸び縮みさせる。
公式の手順との差は issue 026。

`REST` の出どころ: **SMPL-X Body（CC BY 4.0）、courtesy of the Max Planck Institute for Intelligent Systems**。
SMPL-X のうち、作者が商用にも使えるとして公開している部分で、https://smpl-x.is.tue.mpg.de/bodylicense.html に
書いてある。平均の体から24関節の位置だけを取り、左右を平均し、0.1mm で丸めた。この表示は消さないこと。
"""

from __future__ import annotations

import numpy as np

from .geometry import rotation
from .skeleton import (L_ANKLE, L_ELBOW, L_KNEE, L_WRIST, N_JOINTS, PARENTS, R_ANKLE, R_ELBOW, R_KNEE, R_WRIST)

#: 平均の体の、基準の姿勢での関節の位置 [m]。並びは `core/skeleton.py`。x が本人の左、y が上、z が前
REST = np.array([
    (0.0000, -0.3514, 0.0120), (0.0607, -0.4497, -0.0116), (-0.0607, -0.4497, -0.0116), (0.0000, -0.2415, -0.0156),
    (0.1102, -0.8203, -0.0247), (-0.1102, -0.8203, -0.0247), (0.0000, -0.1097, -0.0215), (0.0807, -1.2272, -0.0507),
    (-0.0807, -1.2272, -0.0507), (0.0000, -0.0574, 0.0069), (0.1238, -1.2854, 0.0679), (-0.1238, -1.2854, 0.0679),
    (0.0000, 0.1077, -0.0247), (0.0470, 0.0272, -0.0034), (-0.0470, 0.0272, -0.0034), (0.0000, 0.2682, -0.0040),
    (0.1579, 0.0828, -0.0174), (-0.1579, 0.0828, -0.0174), (0.4206, 0.0285, -0.0519), (-0.4206, 0.0285, -0.0519),
    (0.6712, 0.0379, -0.0608), (-0.6712, 0.0379, -0.0608), (0.7796, 0.0300, -0.0647), (-0.7796, 0.0300, -0.0647)])

#: 本人の長さに合わせる骨（もも・すね・上腕・前腕の、先の関節）。左右の組。
#: ほかの骨は、2つの骨格で関節の場所の決め方が違うので、長さをそのまま写せない
LIMBS = np.array([(L_KNEE, R_KNEE), (L_ANKLE, R_ANKLE), (L_ELBOW, R_ELBOW), (L_WRIST, R_WRIST)])


def _from_parent(rest: np.ndarray) -> np.ndarray:
    """親の関節から見た、各関節の位置 (24,3)。骨盤は 0。"""
    out = rest - rest[list(PARENTS)]
    out[0] = 0
    return out


def fit(joints: np.ndarray) -> np.ndarray:
    """本人の骨格 (24,3) [m]。joints は、本人の SAM 3D Body の24関節 (F,24,3)。

    手足は本人の長さにする（左右は同じにする）。ほかの骨は、手足の比の中央値で、同じだけ伸び縮みさせる。
    """
    bones = _from_parent(REST)
    own = np.median(np.linalg.norm(joints[:, LIMBS] - joints[:, np.take(PARENTS, LIMBS)], axis=-1), axis=0).mean(1)
    ratio = own / np.linalg.norm(bones[LIMBS[:, 0]], axis=1)
    size = np.full(N_JOINTS, np.median(ratio))
    size[LIMBS] = ratio[:, None]
    out = REST.copy()
    for j in range(1, N_JOINTS):
        out[j] = out[PARENTS[j]] + bones[j] * size[j]
    return out


def place(turns: np.ndarray, root: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """関節の角度から、24関節の位置 (F,24,3) [m] を出す。引数は、クラウドが返す `gv_pose.npz` の中身。

    turns は (F,22,3)。先頭が体全体の向きで、続きが、親の関節から見た21関節の曲げ。どれも、回る軸の向き×角度 [rad]。
    root は体の位置 (F,3)、rest は `fit` で作った骨格。手（最後の2つ）には角度が無く、手首と一緒に動く。
    """
    turned, bones = rotation(np.asarray(turns, dtype=float)), _from_parent(rest)
    out = np.empty((len(turned), N_JOINTS, 3))
    out[:, 0] = root + rest[0]
    for j in range(1, N_JOINTS):
        out[:, j] = out[:, PARENTS[j]] + turned[:, PARENTS[j]] @ bones[j]
        if j < turned.shape[1]:
            turned[:, j] = turned[:, PARENTS[j]] @ turned[:, j]
    return out
