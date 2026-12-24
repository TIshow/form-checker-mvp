"""体の表面（ポリゴン）を、見るための座標に置く。**表示用。計測には使わない。**

SAM 3D Body は1コマずつ独立に推定するので、返ってきた表面をそのまま再生すると、体が細かく震え、
映像で止まっている足が床を滑る（生徒の6本で 9〜58cm）。関節と表面に、次の3つを同じように掛ける。

1. 細かい震えをならす（`smooth_pose`）
2. 映像で止まっている足を、3Dでも止める（`core/anchor.py`）
3. 床を水平にし、着いている足を床に付ける

出てくる座標は、x が画像の右、y が上、z が手前（カメラ側）。床が y=0。three.js の既定のカメラと
同じ向きなので、見る側で反転や回転をしなくてよい。左右は入れ替わらない（回転だけで作っている）。
"""

from __future__ import annotations

import numpy as np

from .anchor import LEGS, bend_leg, pin_feet_by_video, pull_feet, still_feet
from .skeleton import PARENTS, PELVIS

#: 震えをならす幅 [秒]。前後それぞれ。30fps では前後1コマになり、何も変わらない
STEADY_S = 0.05
#: 着いている足と床のずれがこれ以内なら、床に付ける [m]。これを超える足は、浮いているとみなす
ON_FLOOR_M = 0.08
#: 床の傾きを求めるのに要る、足の置き場所の奥行きの散らばり [m]。1本だけでは足りないことが多い
MIN_DEPTH_SPREAD_M = 1.0

BONES = tuple((PARENTS[j], j) for j in range(1, len(PARENTS)))


def smooth_pose(x: np.ndarray, fps: float) -> np.ndarray:
    """時間方向にならす (F, ...)。移動平均と違い、2次式を当てはめるので、振った手の弧が縮まない。"""
    F, half = len(x), int(STEADY_S * fps + 1e-6)
    if half < 2 or F < 3:
        return np.asarray(x, dtype=float)
    W = np.zeros((F, F))
    for t in range(F):
        at = np.arange(max(0, t - half), min(F, t + half + 1))
        W[t, at] = np.linalg.pinv(np.vander(at - t, 3, increasing=True))[0]
    return np.tensordot(W, np.asarray(x, dtype=float), axes=1)


def attach(vertices: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """頂点ごとに、いちばん近い骨の番号（`BONES`）と、その骨のどこか（0=付け根、1=先）。"""
    F, n = len(vertices), vertices.shape[1]
    some = np.linspace(0, F - 1, min(F, 9)).round().astype(int)       # 脚が閉じたコマだけだと、反対の脚に付く
    far, along = np.zeros((len(BONES), n)), np.zeros((len(BONES), n))
    for i, (p, c) in enumerate(BONES):
        for t in some:
            axis, v = joints[t, c] - joints[t, p], vertices[t] - joints[t, p]
            s = np.clip(v @ axis / (axis @ axis), 0, 1)
            far[i] += np.linalg.norm(v - s[:, None] * axis, axis=1) / len(some)
            along[i] += s / len(some)
    bone = far.argmin(0)
    return bone, along[bone, np.arange(n)]


def carry(vertices: np.ndarray, joints: np.ndarray, moved: np.ndarray, where: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """関節を joints から moved へ動かしたときの表面。体の移動、膝・足首の動き、足の向きに付いていく。

    膝と足首が動く量は数 cm なので、ももとすねの回転は省く（太さの変化は 2mm 未満）。足だけは、上から見た
    向きを大きく直すことがあるので（`core/anchor.py`）、足首を通る縦の軸のまわりに回す。
    """
    bone, s = where
    body = moved[:, PELVIS] - joints[:, PELVIS]
    out = vertices + body[:, None]
    for h, k, a, toe in LEGS:
        thigh, shin, foot = (bone == BONES.index(b) for b in ((h, k), (k, a), (a, toe)))
        for joint, w in ((k, thigh * s + shin * (1 - s)), (a, shin * s + foot)):
            on = w > 0
            out[:, on] += (moved[:, joint] - joints[:, joint] - body)[:, None] * w[on, None]
        before, after = (x[:, toe] - x[:, a] for x in (joints, moved))
        t = np.arctan2(after[:, 2], after[:, 0]) - np.arctan2(before[:, 2], before[:, 0])
        t = (t + np.pi) % (2 * np.pi) - np.pi
        if np.abs(t).max() > 1e-6:
            twist = foot + shin * np.clip(2 * s - 1, 0, 1)      # 足首でねじ切れないよう、すねの下半分で受ける
            on, at = twist > 0, moved[:, [a]]
            cos, sin = (f(t[:, None] * twist[on]) for f in (np.cos, np.sin))
            x, y, z = np.moveaxis(out[:, on] - at, -1, 0)
            out[:, on] = at + np.stack([x * cos - z * sin, y, x * sin + z * cos], -1)
    return out


def sole(vertices: np.ndarray, where: tuple[np.ndarray, np.ndarray], run: tuple[int, int, int], axis: int, sign: float) -> np.ndarray:
    """その区間の真ん中のコマで、足のいちばん低い点。sign は、axis の値が上へ増えるなら +1。"""
    k, a, b = run
    foot = vertices[(a + b) // 2][where[0] == BONES.index(LEGS[k][2:])]
    return foot[(foot[:, axis] * sign).argmin()]


def floor_slope(spots: list[np.ndarray]) -> float:
    """カメラ座標での床の傾き dy/dz。`spots` はクリップごとの、足を置いた場所 (n,3)。

    同じ置き方のカメラで撮った、何本ものクリップをまとめて渡す。体の大きさの推定が1本ごとに違うので、
    高さはクリップごとに比べ、傾きだけを共通にする。奥行きの散らばりが足りなければ 0（直さない）。
    """
    d = np.concatenate([p - p.mean(0) for p in spots if len(p)] or [np.zeros((1, 3))])
    spread = (d[:, 2] ** 2).sum()
    return float((d[:, 1] * d[:, 2]).sum() / spread) if spread >= MIN_DEPTH_SPREAD_M ** 2 else 0.0


def hold_feet(joints: np.ndarray, vertices: np.ndarray, fps: float) -> dict:
    """震えをならし、映像で止まっている足を止める。カメラ座標のまま返す。カメラは動いていないこと。"""
    root = joints[:, [PELVIS]]
    J, V = (smooth_pose(x - root, fps) + root for x in (joints, vertices))
    where, runs = attach(V, J), still_feet(J, fps)
    P = pin_feet_by_video(J, fps)
    if P is None:
        P, runs = J, []
    S = carry(V, J, P, where)
    return {"joints": P, "vertices": S, "where": where, "runs": runs, "fps": fps,
            "spots": np.array([sole(S, where, r, 1, -1) for r in runs]).reshape(-1, 3)}


def place(held: dict, slope: float, center_x: float, center_z: float) -> tuple[np.ndarray, np.ndarray]:
    """床を水平にし、着いている足を床に付けて、見る座標に直す。(関節, 表面)"""
    c, s = np.array([1.0, slope]) / np.hypot(1, slope)
    # カメラ座標 (右, 下, 奥) → (右, 上, 手前)。床の傾きぶんだけ、左右の軸のまわりに回す
    R = np.array([[1, 0, 0], [0, -c, s], [0, -s, -c]])
    turn = lambda x: (x - [center_x, 0, center_z]) @ R.T
    J, V, where = turn(held["joints"]), turn(held["vertices"]), held["where"]
    runs = held["runs"]
    low = np.array([sole(V, where, r, 1, 1)[1] for r in runs])
    ground = np.median(low) if len(low) else np.median(V[..., 1].min(1))
    J[..., 1] -= ground
    V[..., 1] -= ground
    M, gaps = J.copy(), []
    for k, a, b in runs:
        y = V[:, where[0] == BONES.index(LEGS[k][2:]), 1].min(1)
        gaps.append(np.outer(-y if abs(np.median(y[a:b])) <= ON_FLOOR_M else 0 * y, [0, 1, 0]))
    pull_feet(M, runs, gaps, held["fps"])
    S = carry(V, J, M, where)
    # 踏み替えている足が床より下に出た分は、膝を曲げて床の上に戻す
    N = M.copy()
    for leg in LEGS:
        under = np.maximum(0, -S[:, where[0] == BONES.index(leg[2:]), 1].min(1))
        bend_leg(N, leg, np.c_[0 * under, under, 0 * under])
    return N, carry(S, M, N, where)
