"""GVHMR と SAM 3D Body の復元を、1つの関節列にする。

得意なところが逆なので、良いほうだけを取る。生徒のフォアハンド6本を、コートの線から測った靴の位置
（26か所）と、映像の上の足首で確かめた（issue 021「復元の選び方」）。

    同じ動画・同じレンズで               SAM 3D Body   GVHMR   組み合わせ
    足首の、映像の上でのずれ（体の高さ比）    0.5%        1.2%      0.6%
    着いている足の向きのずれ                 12°         8°        7°
    足の置き場所の、奥行きのずれ             12cm        10cm      10cm
    ゆっくり動くところの震え [mm/コマ²]      4.7         0.8       0.5

- **SAM 3D Body** は1枚ずつ見る。映像の上の位置は正確だが、奥行きは1コマごとに揺れる
- **GVHMR** は動き全体を見る。奥行きと動きは滑らかだが、手足が映像から 5〜10cm ずれる

そこで、どの関節も SAM 3D Body が指す視線（カメラからその点へ向かう線）の上に置き、線の上のどこに
置くかを、GVHMR の奥行きと骨の長さで決める。
"""

from __future__ import annotations

import numpy as np

from .filter import lowpass, smooth_pose
from .skeleton import PARENTS, PELVIS

#: ゆっくり動く関節（SLOW 以下）は `lowpass` で長めに、速い関節（FAST 以上）は `smooth_pose` でならす [m/s]
SLOW, FAST = 0.4, 1.5
#: ゆっくり動くものをならす幅 [秒]
LONG_S = 0.05
#: 骨の長さと、GVHMR の奥行きの、信用できる幅 [m]
BONE_M, DEPTH_M = 0.05, 0.05


def _bones(J: np.ndarray) -> np.ndarray:
    """各コマの骨の長さ (F,23)。"""
    return np.linalg.norm(J[:, 1:] - J[:, PARENTS[1:]], axis=-1)


def _settle(pose: np.ndarray, fps: float) -> np.ndarray:
    """1コマごとの震えをならす。ゆっくり動く関節ほど強く、振っている腕は弧を縮めない。"""
    slow = lowpass(pose, LONG_S, fps)
    speed = np.linalg.norm(np.gradient(slow, axis=0), axis=-1) * fps
    fast = lowpass(np.clip((speed - SLOW) / (FAST - SLOW), 0, 1), 0.03, fps)[..., None]
    return fast * smooth_pose(pose, fps) + (1 - fast) * slow


def combine(gvhmr: np.ndarray, sam3d: np.ndarray, fps: float) -> np.ndarray:
    """2つの関節列 (F,24,3) を組み合わせる。どちらもカメラ座標（+Z が奥）で、**同じレンズ**で復元したもの。"""
    A, B = np.asarray(gvhmr, dtype=float), np.asarray(sam3d, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"2つの復元のコマ数か関節の数が違います: {A.shape} と {B.shape}")
    root = lowpass(B[:, PELVIS], LONG_S, fps)
    pose = _settle(B - B[:, [PELVIS]], fps)
    length = _bones(pose)
    seen = pose + root[:, None]
    ray = seen / seen[..., 2:]                                          # 奥行き1mのところで、視線が通る点

    # GVHMR の体の大きさを SAM 3D Body に合わせる。骨盤の奥行きは、動きだけを GVHMR から取る
    scale = np.median(np.median(_bones(B), axis=0) / np.median(_bones(A), axis=0))
    depth = smooth_pose(A[..., 2] - A[:, [PELVIS], 2], fps) * scale
    z = lowpass(A[:, PELVIS, 2] * scale, LONG_S, fps)
    out = np.empty_like(B)
    out[:, PELVIS] = ray[:, PELVIS] * (z + np.median(root[:, 2] - z))[:, None]
    for j in range(1, len(PARENTS)):
        p = PARENTS[j]
        want = out[:, p, 2] + depth[:, j] - depth[:, p]
        z = want.copy()
        for _ in range(8):                                              # 骨の長さと奥行きの、ずれの二乗和を最小にする
            bone = ray[:, j] * z[:, None] - out[:, p]
            now = np.linalg.norm(bone, axis=1)
            slope = (bone * ray[:, j]).sum(1) / now
            z -= (((now - length[:, j - 1]) * slope / BONE_M ** 2 + (z - want) / DEPTH_M ** 2)
                  / (slope ** 2 / BONE_M ** 2 + 1 / DEPTH_M ** 2))
        out[:, j] = ray[:, j] * z[:, None]
    return out
