"""体の表面（ポリゴン）を、見るための座標に置く。**表示用。計測には使わない。**

表面は SAM 3D Body から来る。1コマずつ独立に推定しているので、そのまま再生すると、体が細かく震え、
映像で止まっている足が床を滑る（生徒の6本で 9〜58cm）。関節と表面に、次の4つを同じように掛ける。

1. 細かい震えをならす（`smooth_pose`）
2. GVHMR と組み合わせた関節（`core/combine.py`）があれば、表面をそちらへ移す（`drape`）
3. 映像で止まっている足を、3Dでも止める（`core/feet.py`）
4. 床を水平にし、着いている足を床に付ける

出てくる座標は、x が画像の右、y が上、z が手前（カメラ側）。床が y=0。three.js の既定のカメラと
同じ向きなので、見る側で反転や回転をしなくてよい。左右は入れ替わらない（回転だけで作っている）。
"""

from __future__ import annotations

import numpy as np

from .feet import bend_leg, pin_feet_by_video, pull_feet, still_feet
from .filter import smooth_pose
from .geometry import steady_box, unit
from .skeleton import (FEET, L_COLLAR, L_HIP, L_SHOULDER, LEGS, NECK, PARENTS, PELVIS, R_COLLAR, R_HIP, R_SHOULDER,
                       SPINE1, SPINE2, SPINE3)

#: 着いている足と床のずれがこれ以内なら、床に付ける [m]。これを超える足は、浮いているとみなす
ON_FLOOR_M = 0.08
#: 床の傾きを求めるのに要る、足の置き場所の散らばり [m]。画面の横（0）と、奥行き（2）。奥行きは推定が弱いので、
#: 1本だけでは足りないことが多い
MIN_SPREAD_M = {0: 0.5, 2: 1.0}
#: 体を囲む枠の余白。枠の高さに対する割合。服と靴のぶん
MARGIN = 0.015

BONES = tuple((PARENTS[j], j) for j in range(1, len(PARENTS)))
#: 胴のうち、ひとまとまりで動く関節
HIPS, CHEST = [PELVIS, L_HIP, R_HIP, SPINE1, SPINE2], [SPINE3, NECK, L_COLLAR, R_COLLAR, L_SHOULDER, R_SHOULDER]


def pack(points: np.ndarray) -> np.ndarray:
    """頂点 (F, V, 3)（0.1mm 刻みの int16）を、圧縮がよく効く並びに直す。(2, F, 3, V) の uint8。

    体は1コマでは少ししか動かないので、前のコマとの差にすると、ほとんどが小さい数になる。それを下の桁と上の桁に
    分けて並べると、zlib で約3分の1になる。`unpack` で、1つも違わずに元へ戻る。
    画面のほうで戻すのは `web/surface.js` の `unpack`。
    """
    x = points.astype("<i2").transpose(0, 2, 1)
    step = x.copy()
    step[1:] -= x[:-1]                                                  # int16 をはみ出しても、足し戻せば元に戻る
    return np.moveaxis(np.ascontiguousarray(step).view(np.uint8).reshape(*step.shape, 2), -1, 0)


def unpack(packed: np.ndarray) -> np.ndarray:
    """`pack` の逆。"""
    low, high = packed.astype(np.uint16)
    return (low | high << 8).astype(np.int16).cumsum(0, dtype=np.int16).transpose(0, 2, 1)


def outline(vertices: np.ndarray, focal: float, size: tuple[int, int]) -> np.ndarray:
    """体の表面（カメラ座標）を映像に戻し、ちょうど囲む枠 [左, 上, 右, 下] [px] にする。(F, 4)

    関節から作る枠（`pipeline/people.py`）は、手足の先を余白で補うので、腕を伸ばしたコマで大きさが
    10% 以上ずれる。こちらのずれは 3% 以内（生徒の6本で、人を探す専用の検出器の枠と比べた）。
    """
    seen = vertices[..., :2] / vertices[..., 2:] * focal + np.asarray(size) / 2
    low, high = seen.min(1), seen.max(1)
    room = MARGIN * (high - low)[:, 1:]
    return steady_box(np.concatenate([low - room, high + room], 1), size)


def _near(vertices: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """骨ごと・頂点ごとの、骨までの距離と、いちばん近い点が骨のどこか（0=付け根、1=先）。どちらも (骨, 頂点)。"""
    F, n = len(vertices), vertices.shape[1]
    some = np.linspace(0, F - 1, min(F, 9)).round().astype(int)       # 脚が閉じたコマだけだと、反対の脚に付く
    far, along = np.zeros((len(BONES), n)), np.zeros((len(BONES), n))
    for i, (p, c) in enumerate(BONES):
        for t in some:
            axis, v = joints[t, c] - joints[t, p], vertices[t] - joints[t, p]
            s = np.clip(v @ axis / (axis @ axis), 0, 1)
            far[i] += np.linalg.norm(v - s[:, None] * axis, axis=1) / len(some)
            along[i] += s / len(some)
    return far, along


def attach(vertices: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """頂点ごとに、いちばん近い骨の番号（`BONES`）と、その骨のどこか（0=付け根、1=先）。"""
    far, along = _near(vertices, joints)
    bone = far.argmin(0)
    return bone, along[bone, np.arange(len(bone))]


def _turns(joints: np.ndarray, moved: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """joints から moved への、骨ごとの回転 (F,3,3)。"""
    out, F = {}, len(joints)
    for group in (HIPS, CHEST):                                 # 胴は、まとまって動く関節の全体から
        x, y = (q[:, group] - q[:, group].mean(1, keepdims=True) for q in (joints, moved))
        u, _, vt = np.linalg.svd(np.einsum("fki,fkj->fij", x, y))
        flip = np.ones((F, 3))
        flip[:, 2] = np.sign(np.linalg.det(u) * np.linalg.det(vt))
        turn = np.einsum("fki,fk,fjk->fij", vt, flip, u)
        out.update({b: turn for b in BONES if set(b) <= set(group)})
    for p, c in BONES:
        if (p, c) in out:
            continue
        a, b = (q[:, c] - q[:, p] for q in (joints, moved))
        if (p, c) in FEET:                                      # 足は、縦の軸のまわりだけ。傾けると靴底が床から浮く
            t = np.arctan2(b[:, 2], b[:, 0]) - np.arctan2(a[:, 2], a[:, 0])
            cos, sin, o, i = np.cos(t), np.sin(t), np.zeros(F), np.ones(F)
            out[p, c] = np.moveaxis(np.array([[cos, o, -sin], [o, i, o], [sin, o, cos]]), 2, 0)
        else:                                                   # 手足は、骨の向きが変わった分だけ
            a, b = unit(a), unit(b)
            (x, y, z), o = np.cross(a, b).T, np.zeros(F)
            k = np.moveaxis(np.array([[o, -z, y], [z, o, -x], [-y, x, o]]), 2, 0)
            out[p, c] = np.eye(3) + k + k @ k / (1 + (a * b).sum(1))[:, None, None]
    return out


def drape(vertices: np.ndarray, joints: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """体じゅうの関節を joints から moved へ動かしたときの表面。骨と一緒に動き、回る。近い骨ほど強く付いていく。

    いちばん近い骨だけに付けると、受け持ちの骨が変わる境目（腰や肩）で表面が割れる。
    """
    far, along = _near(vertices, joints)
    share = 1 / (far + 0.01) ** 4
    share /= share.sum(0)
    share[share < 0.003] = 0
    share /= share.sum(0)
    out, turns = np.zeros(vertices.shape), _turns(joints, moved)
    for (p, c), w, s in zip(BONES, share, along):
        on = w > 0
        s = 0 * s[on, None] if (p, c) in FEET else s[on, None]  # 足は足首を中心に回す。長さは変えない
        old, new = (q[:, [p]] + s * (q[:, [c]] - q[:, [p]]) for q in (joints, moved))
        out[:, on] += w[on, None] * (new + np.einsum("fij,fnj->fni", turns[p, c], vertices[:, on] - old))
    return out


def carry(vertices: np.ndarray, joints: np.ndarray, moved: np.ndarray, where: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """足を止めるために joints から moved へ動かしたときの表面。体の移動、膝・足首の動き、足の向きに付いていく。

    膝と足首が動く量は数 cm なので、ももとすねの回転は省く（太さの変化は 2mm 未満）。足だけは、上から見た
    向きを大きく直すことがあるので（`core/feet.py`）、足首を通る縦の軸のまわりに回す。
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


def sole(vertices: np.ndarray, where: tuple[np.ndarray, np.ndarray], run: tuple[int, int, int]) -> np.ndarray:
    """その区間の真ん中のコマで、足のいちばん低い点（カメラ座標なので、y が最も大きい点）。"""
    k, a, b = run
    foot = vertices[(a + b) // 2][where[0] == BONES.index(LEGS[k][2:])]
    return foot[foot[:, 1].argmax()]


def floor_slope(spots: list[np.ndarray], axis: int = 2) -> float:
    """カメラ座標での床の傾き。axis が 2 なら奥へ dy/dz、0 なら画面の右へ dy/dx。`spots` はクリップごとの、足を置いた場所 (n,3)。

    同じ置き方のカメラで撮った、何本ものクリップをまとめて渡す。体の大きさの推定が1本ごとに違うので、
    高さはクリップごとに比べ、傾きだけを共通にする。置き場所の散らばりが足りなければ 0（直さない）。
    """
    d = np.concatenate([p - p.mean(0) for p in spots if len(p)] or [np.zeros((1, 3))])
    spread = (d[:, axis] ** 2).sum()
    return float((d[:, 1] * d[:, axis]).sum() / spread) if spread >= MIN_SPREAD_M[axis] ** 2 else 0.0


def standing(held: dict, frame: int) -> np.ndarray:
    """そのコマにいちばん近いときに着いていた足の、床に着いている点（カメラ座標）。

    走り続けていて止まった足が無ければ、そのコマで体のいちばん低い点。
    """
    V = held["vertices"][frame]
    return min(zip(held["runs"], held["spots"]), key=lambda p: max(p[0][1] - frame, frame - p[0][2], 0),
               default=(None, V[V[:, 1].argmax()]))[1]


def hold_feet(joints: np.ndarray, vertices: np.ndarray, fps: float, body: np.ndarray | None = None) -> dict:
    """震えをならし、映像で止まっている足を止める。カメラ座標のまま返す。カメラは動いていないこと。

    body は、表面と一緒に復元された関節。joints がそれと違うとき（GVHMR と組み合わせたとき）に渡すと、
    表面を joints に合わせて動かす。足が止まっているかは、映像の上の位置がならされていない body で見る。
    """
    seen = joints if body is None else body
    root = seen[:, [PELVIS]]
    B, V = (smooth_pose(x - root, fps) + root for x in (seen, vertices))
    where, runs = attach(V, B), still_feet(B, fps)
    J = B
    if body is not None:
        J = np.asarray(joints, dtype=float)
        V = drape(V, B, J)
    P = pin_feet_by_video(J, fps, runs)
    if P is None:
        P, runs = J, []
    S = carry(V, J, P, where)
    return {"joints": P, "vertices": S, "where": where, "runs": runs, "fps": fps,
            "spots": np.array([sole(S, where, r) for r in runs]).reshape(-1, 3)}


def place(held: dict, slope: float, center_x: float, center_z: float, tilt: float = 0.0,
          level_x: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """床を水平にし、着いている足を床に付けて、見る座標に直す。(関節, 表面)

    tilt は、地面そのものが画面の右へ上がっていく割合（マウンド）。体は映像のとおりに立たせたまま、床のほうを
    傾いた面とみなす。床の高さは、見る座標の x が level_x のところで 0。
    """
    c, s = np.array([1.0, slope]) / np.hypot(1, slope)
    # カメラ座標 (右, 下, 奥) → (右, 上, 手前)。床の傾きぶんだけ、左右の軸のまわりに回す
    R = np.array([[1, 0, 0], [0, -c, s], [0, -s, -c]])
    turn = lambda x: (x - [center_x, 0, center_z]) @ R.T
    J, V, where = turn(held["joints"]), turn(held["vertices"]), held["where"]
    runs = held["runs"]
    height = lambda X: X[..., 1] - tilt * (X[..., 0] - level_x)       # 床からの高さ
    soles = lambda X: [height(X[:, where[0] == BONES.index(leg[2:])]).min(1) for leg in LEGS]
    low = soles(V)
    ground = np.median([low[k][(a + b) // 2] for k, a, b in runs] if runs else height(V).min(1))
    J[..., 1] -= ground
    V[..., 1] -= ground
    M, gaps = J.copy(), []
    for k, a, b in runs:
        y = low[k] - ground
        gaps.append(np.outer(-y if abs(np.median(y[a:b])) <= ON_FLOOR_M else 0 * y, [0, 1, 0]))
    pull_feet(M, runs, gaps, held["fps"])
    S = carry(V, J, M, where)
    # 踏み替えている足が床より下に出た分は、膝を曲げて床の上に戻す
    N = M.copy()
    for leg, y in zip(LEGS, soles(S)):
        under = np.maximum(0, -y)
        bend_leg(N, leg, np.c_[0 * under, under, 0 * under])
    return N, carry(S, M, N, where)
