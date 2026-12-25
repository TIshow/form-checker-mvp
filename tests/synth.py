"""検証用の合成サーブデータを生成する。

タイミングは全て「秒」で定義する。フレーム番号で定義すると fps を変えたときに
動作の速さまで変わってしまい、「30fpsでは連鎖を判定しない」といった
フレームレート依存の挙動を正しく検証できないため。

回転はシグモイドで与える。角度をガウス関数にすると角速度（＝角度の変化率）の
ピークが中心から±σずれてしまい、「いつ最も速く回ったか」を意図通りに作れない。
"""

from __future__ import annotations

import numpy as np

from core import skeleton as S
from core import surface

UP_AXIS = 1       # y-up
UP_SIGN = 1.0

DUR = 6.9         # クリップ長 [s]
T_LOAD = 2.90     # 沈み込み [s]
T_CONTACT = 3.43  # 打点 [s]


def _gauss(t, center, sigma):
    return np.exp(-((t - center) ** 2) / (2 * sigma ** 2))


def _sigmoid(t, center, tau):
    return 1.0 / (1.0 + np.exp(-(t - center) / tau))


def _swing(t, t_peak, t_fall, amp, tau=0.05):
    """t_peak で加速し t_fall で戻る回転。角速度のピークが t_peak に来る。"""
    return amp * _sigmoid(t, t_peak, tau) * (1.0 - _sigmoid(t, t_fall, 0.12))


def synth_serve(fps: float = 30.0, good_chain: bool = True,
                contact_late: bool = False, deep_knee: bool = True):
    """右利きサーブを模した (joints, com) を返す。

    good_chain=False   肩が腰より先にピーク（上体が早く開く）
    contact_late=True  重心の頂点より遅れて打点が来る
    deep_knee=False    沈み込みが浅い
    """
    F = int(DUR * fps)
    t = np.arange(F) / fps
    J = np.zeros((F, 24, 3))

    pelvis_h = 1.0 - 0.05 * _gauss(t, T_LOAD, 0.40) + 0.12 * _gauss(t, T_CONTACT, 0.27)
    # 深い沈み込みで膝の関節角が文献のプロ相当(約115°)まで下がるようにする。
    # 浅い場合は 160°台にとどまる。
    knee_bend = 0.42 * _gauss(t, T_LOAD, 0.40) * (1.0 if deep_knee else 0.06)

    # 角速度がピークになる時刻 [s]。腰→肩→上腕→前腕 の順が理想。
    if good_chain:
        t_hip, t_sh = T_CONTACT - 0.30, T_CONTACT - 0.22
    else:
        t_hip, t_sh = T_CONTACT - 0.15, T_CONTACT - 0.34
    t_ua, t_fa = T_CONTACT - 0.14, T_CONTACT - 0.06
    t_fall = T_CONTACT + 0.40
    # 遅れ打点は閾値(0.10s)から十分離す。境界に乗ると全身重心の導出差で揺れるため。
    t_reach = T_CONTACT + (0.38 if contact_late else 0.0)

    hip_ang = _swing(t, t_hip, t_fall, 1.0)
    sh_ang = _swing(t, t_sh, t_fall, 1.4)
    ua_ang = _swing(t, t_ua, t_fall, np.pi / 2)   # 上腕: 水平→垂直
    fa_ang = _swing(t, t_fa, t_fall, np.pi / 2)   # 前腕: 上腕より少し遅れて

    for i in range(F):
        h = pelvis_h[i]
        J[i, S.PELVIS] = [0, h, 0]
        J[i, S.SPINE1] = [0, h + 0.10, 0]
        J[i, S.SPINE2] = [0, h + 0.20, 0]
        J[i, S.SPINE3] = [0, h + 0.30, 0]
        J[i, S.NECK] = [0, h + 0.45, 0]
        J[i, S.HEAD] = [0, h + 0.60, 0]

        # 脚: 膝を曲げると膝が前に出て、足首は接地したまま
        for sgn, knee, ankle, foot in [
            (-1, S.L_KNEE, S.L_ANKLE, S.L_FOOT),
            (+1, S.R_KNEE, S.R_ANKLE, S.R_FOOT),
        ]:
            J[i, knee] = [sgn * 0.10, h - 0.45 + knee_bend[i] * 0.5, knee_bend[i] * 0.9]
            J[i, ankle] = [sgn * 0.10, 0.08, 0]
            J[i, foot] = [sgn * 0.10, 0.02, 0.10]

        a, s = hip_ang[i], sh_ang[i]
        J[i, S.L_HIP] = [-0.10 * np.cos(a), h, -0.10 * np.sin(a)]
        J[i, S.R_HIP] = [0.10 * np.cos(a), h, 0.10 * np.sin(a)]
        J[i, S.L_SHOULDER] = [-0.18 * np.cos(s), h + 0.42, -0.18 * np.sin(s)]
        J[i, S.R_SHOULDER] = [0.18 * np.cos(s), h + 0.42, 0.18 * np.sin(s)]
        J[i, S.L_COLLAR] = J[i, S.L_SHOULDER] * 0.5
        J[i, S.R_COLLAR] = J[i, S.R_SHOULDER] * 0.5

        # 右腕: 上腕・前腕がそれぞれ水平→垂直に起き上がる（向きが大きく変わる）
        reach = 1.0 + 0.60 * _gauss(t[i], t_reach, 0.25)
        ua = np.array([np.cos(ua_ang[i]), np.sin(ua_ang[i]), 0.0])
        fa = np.array([np.cos(fa_ang[i]), np.sin(fa_ang[i]), 0.0])
        J[i, S.R_ELBOW] = np.array(J[i, S.R_SHOULDER]) + 0.28 * reach * ua
        J[i, S.R_WRIST] = J[i, S.R_ELBOW] + 0.26 * reach * fa
        J[i, S.R_HAND] = J[i, S.R_WRIST] + 0.09 * reach * fa

        # 左腕は下ろしたまま（利き手判定が右になるように）
        J[i, S.L_ELBOW] = [-0.30, h + 0.20, 0]
        J[i, S.L_WRIST] = [-0.32, h + 0.02, 0]
        J[i, S.L_HAND] = [-0.33, h - 0.05, 0]

    com = J[:, [S.PELVIS, S.NECK, S.L_HIP, S.R_HIP]].mean(axis=1)
    return J, com


# -- ストローク --------------------------------------------------------------
#: カメラの位置 -> (画面の右, 画面の奥)。値は (本人の右, ネット側) の成分
CAMERAS = {"behind": ((1, 0), (0, 1)), "front": ((-1, 0), (0, -1)),
           "side_right": ((0, 1), (-1, 0)), "side_left": ((0, -1), (1, 0))}


def _bend(a, c, length, pole):
    """a と c を、長さの等しい2本の骨でつなぐ関節の位置。pole の側へ曲がる。"""
    ac = c - a
    d = np.linalg.norm(ac)
    side = pole - ac * (pole @ ac) / d ** 2
    return (a + c) / 2 + side / np.linalg.norm(side) * np.sqrt(max(length ** 2 - d ** 2 / 4, 0.0))


def synth_stroke(kind: str = "forehand", hand: str = "right", camera: str = "behind", fps: float = 60.0,
                 contact: float = 1.21, dur: float = 1.9, turn_deg: float = 80.0,
                 lean_net: float = 12.0, lean_ball: float = -7.0, sam3d: bool = True):
    """片手フォア・両手バックを模した (関節列, 答え) を返す。答えは打点の瞬間の正確な値。

    座標はカメラ基準。`sam3d=True` は上が -Y（SAM 3D Body）、False は上が +Y（GVHMR）。
    """
    side = 1.0 if (kind == "forehand") == (hand == "right") else -1.0       # 打つ側。本人の右が +1
    hit, other = (0, 1) if hand == "right" else (1, 0)                      # SIDED は (右, 左) の順
    apart, ahead = 0.55, 0.30
    phi_c, phi_b, phi_f = np.arctan2(ahead, apart), np.radians(-50), np.radians(130)
    share, tau = (phi_c - phi_b) / (phi_f - phi_b), 0.05
    mid = contact - tau * np.log(share / (1 - share))                       # 打点でちょうど phi_c を通る

    def pose(t):
        """1つの瞬間の姿勢。並びは (本人の右, 高さ, ネット側)。"""
        P = np.zeros((24, 3))
        back, fwd = _sigmoid(t, contact - 0.75, 0.06), _sigmoid(t, mid, tau)
        phi = np.radians(90) + (phi_b - np.radians(90)) * back + (phi_f - phi_b) * fwd
        psi = np.radians(-turn_deg * back + (turn_deg / share) * fwd)       # 打点で正面を向く
        h = 0.95 - 0.12 * _gauss(t, contact - 0.25, 0.25)
        radius = 0.40 + (np.hypot(apart, ahead) - 0.40) * back
        around = lambda r, a, y: np.array([r * np.cos(a), y, r * np.sin(a)]) * np.array([side, 1.0, 1.0])

        for j, y in ((S.PELVIS, 0), (S.SPINE1, .1), (S.SPINE2, .2), (S.SPINE3, .3), (S.NECK, .45), (S.HEAD, .6)):
            P[j] = [0, h + y, 0]
        for k, s in ((0, 1.0), (1, -1.0)):                                  # 本人の右、左
            put = lambda name: S.SIDED[name][k]
            flip = s * side                                                 # 打つ側の肩は phi と同じ向きに回る
            P[put("shoulder")] = around(0.18 * flip, psi, h + 0.42)
            P[put("hip")] = around(0.10 * flip, psi * 0.6, h)
            ankle, knee, foot, collar = ((S.R_ANKLE, S.R_KNEE, S.R_FOOT, S.R_COLLAR),
                                         (S.L_ANKLE, S.L_KNEE, S.L_FOOT, S.L_COLLAR))[k]
            P[ankle], P[foot] = [s * 0.2, 0.08, 0], [s * 0.2, 0.02, 0.12]
            P[knee] = _bend(P[put("hip")], P[ankle], 0.46, np.array([0, 0, 1.0]))
            P[collar] = (P[put("shoulder")] + P[S.NECK]) / 2
        for j in (S.SPINE1, S.SPINE2, S.SPINE3, S.NECK, S.HEAD, *S.SIDED["shoulder"], S.L_COLLAR, S.R_COLLAR):
            P[j] += (P[j, 1] - h) * np.array([side * np.tan(np.radians(lean_ball)), 0, np.tan(np.radians(lean_net))])
        wrist = around(radius, phi, h + 0.05 + 0.35 * _sigmoid(t, contact + 0.15, 0.03))
        spare = wrist + [0, 0.08, 0] if kind == "backhand" else around(0.35, psi + 2.0, h + 0.15)
        for k, w in ((hit, wrist), (other, spare)):
            sh, el, wr, ha = (S.SIDED[n][k] for n in ("shoulder", "elbow", "wrist", "hand"))
            P[wr], P[ha] = w, w + (w - P[sh]) * 0.15
            P[el] = _bend(P[sh], w, 0.32, np.array([0, -1.0, 0]))
        return P

    (rx, rz), (dx, dz) = CAMERAS[camera]
    sg = 1.0 if sam3d else -1.0

    def shoot(P):
        return np.stack([sg * (rx * P[..., 0] + rz * P[..., 2]), -sg * P[..., 1], dx * P[..., 0] + dz * P[..., 2]], -1)

    J = np.stack([shoot(pose(i / fps)) for i in range(int(dur * fps))])
    at = pose(contact)
    arm = [at[S.SIDED[n][hit]] for n in ("shoulder", "elbow", "wrist")]
    cos = np.dot(arm[0] - arm[1], arm[2] - arm[1]) / np.linalg.norm(arm[0] - arm[1]) / np.linalg.norm(arm[2] - arm[1])
    return J, {"contact": contact, "racket_side": "RL"[hit], "ahead_cm": ahead * 100, "apart_cm": apart * 100,
               "height_cm": (arm[2][1] - 0.02) * 100, "elbow_deg": float(np.degrees(np.arccos(cos))), "turn_deg": turn_deg,
               "lean_net": lean_net, "lean_ball": lean_ball}


def synth_golf(n=90, idle=0, finish_high=True):
    """アドレス → トップ → インパクト → フィニッシュ の合成スイング。

    `finish_high` はフィニッシュで手がトップより高く上がる、実際のゴルフで
    普通に起きる形。これを入れないと下のバグを再現できない。
    """
    F = n + idle
    J = np.zeros((F, 24, 3))
    for j, h in {0: .95, 1: .90, 2: .90, 3: 1.05, 4: .50, 5: .50, 6: 1.15,
                 7: .08, 8: .08, 9: 1.25, 10: .02, 11: .02, 12: 1.45,
                 13: 1.42, 14: 1.42, 15: 1.65, 16: 1.40, 17: 1.40}.items():
        J[:, j, 1] = h
    J[:, [1, 4, 7, 10, 13, 16], 0] = -0.18
    J[:, [2, 5, 8, 11, 14, 17], 0] = 0.18

    t = np.clip((np.arange(F) - idle) / max(n - 1, 1), 0, 1)
    # ダウンスイングが最も速い（実際のスイングと同じ）。ここが最速でないと
    # 「手の最高速＝インパクト」の代用が成り立たない
    top_t, imp_t = 0.35, 0.55
    top_h, imp_h = 1.70, 0.78
    fin_h = 2.00 if finish_high else 1.50
    h = np.where(t <= top_t, 0.80 + (top_h - 0.80) * (t / top_t),
        np.where(t <= imp_t, top_h - (top_h - imp_h) * ((t - top_t) / (imp_t - top_t)),
                 imp_h + (fin_h - imp_h) * ((t - imp_t) / (1 - imp_t))))
    h[:idle] = 0.80
    # フォロースルーで手は左肩（リード側）の上へ。side() はここを見る
    side_shift = np.where(t > imp_t, -0.30 * (t - imp_t) / (1 - imp_t), 0.0)
    for w, dx in ((20, -.10), (21, .10), (22, -.12), (23, .12)):
        J[:, w, 1] = h
        J[:, w, 0] = dx + side_shift
    # トップまでは左腕(リード)が伸び右肘が曲がる。フィニッシュでは入れ替わる
    lead = t <= imp_t
    J[:, 18, 1] = np.where(lead, (J[:, 16, 1] + J[:, 20, 1]) / 2,
                           (J[:, 16, 1] + J[:, 20, 1]) / 2 + 0.12)
    J[:, 19, 1] = np.where(lead, (J[:, 17, 1] + J[:, 21, 1]) / 2 + 0.12,
                           (J[:, 17, 1] + J[:, 21, 1]) / 2)
    J[:, 18, 0], J[:, 19, 0] = -0.14, 0.14
    return J


def synth_standing(offsets, tilt_deg=0.0):
    """重心を与えた軌跡で動かす直立スケルトン。"""
    F = len(offsets)
    J = np.zeros((F, 24, 3))
    for j, h in {0: .95, 1: .90, 2: .90, 3: 1.05, 4: .50, 5: .50, 6: 1.15,
                 7: .08, 8: .08, 9: 1.25, 10: .02, 11: .02, 12: 1.45,
                 13: 1.42, 14: 1.42, 15: 1.65, 18: 1.15, 19: 1.15,
                 20: .92, 21: .92, 22: .86, 23: .86}.items():
        J[:, j, 1] = h
    J[:, [1, 4, 7, 10, 13, 18, 20, 22], 0] = -0.18
    J[:, [2, 5, 8, 11, 14, 19, 21, 23], 0] = 0.18
    a, half = np.radians(tilt_deg), 0.18
    J[:, 16, 0], J[:, 16, 1] = -half * np.cos(a), 1.40 + half * np.sin(a)
    J[:, 17, 0], J[:, 17, 1] = half * np.cos(a), 1.40 - half * np.sin(a)
    # 揺れは**足元に対する**重心の動きなので、足首・つま先は動かさない。
    # 全身をずらすと「カメラ空間の並進ゆらぎ」と同じで、揺れとは数えない。
    moved = np.ones(24, bool); moved[[7, 8, 10, 11]] = False
    J[:, moved] += offsets[:, None, :]
    return J


def synth_pitch(n=80, fps=24.0, mound_drop=0.20):
    """合成の投球。**踏み出し足が軸足より低く着く**（マウンドの傾斜）。

    高さで接地を判定していたときは、これで接地が取れなかった。
    """
    J = np.zeros((n, 24, 3))
    for j, h in {0: .95, 1: .90, 2: .90, 3: 1.05, 6: 1.15, 9: 1.25, 12: 1.45,
                 13: 1.42, 14: 1.42, 15: 1.65, 16: 1.40, 17: 1.40,
                 18: 1.15, 19: 1.15, 20: .92, 21: .92, 22: .86, 23: .86}.items():
        J[:, j, 1] = h
    J[:, [1, 13, 16, 18, 20, 22], 0] = -0.18
    J[:, [2, 14, 17, 19, 21, 23], 0] = 0.18

    lift, contact, release = 12, int(n * 0.70), int(n * 0.70) + 3
    t = np.arange(n)
    # 軸足(右)はプレート上で固定
    J[:, 5, 1], J[:, 8, 1], J[:, 11, 1] = .50, .08, .02
    J[:, [5, 8, 11], 0] = 0.18
    # 踏み出し足(左)は上がって前へ出て、接地したら止まる。着地点は軸足より低い
    fwd = np.clip((t - lift) / (contact - lift), 0, 1) ** 1.4 * 1.35
    up = np.where(t < lift, 0.0,
                  np.clip(np.sin(np.pi * np.clip((t - lift) / (contact - lift), 0, 1)), 0, 1) * 0.55)
    drop = np.clip((t - lift) / (contact - lift), 0, 1) * mound_drop
    for j, base in ((4, .50), (7, .08), (10, .02)):
        J[:, j, 1] = base + up - drop
        J[:, j, 0] = -0.18
        J[:, j, 2] = fwd
    J[:, 0, 2] = fwd * 0.45                       # 骨盤も前へ
    # 投球腕(右手首)はリリースで最速
    swing = np.exp(-((t - release) / 2.2) ** 2)
    J[:, 21, 2] = swing * 1.1
    J[:, 21, 1] = .92 + swing * 0.55
    return J, lift, contact, release, fps


def synth_batting(n=72, fps=24.0, stride_m=0.30):
    """合成の打撃。右打ち＝左足が踏み出し足。接地の数フレーム後に手が最速。"""
    J = np.zeros((n, 24, 3))
    for j, h in {0: .95, 1: .90, 2: .90, 3: 1.05, 6: 1.15, 9: 1.25, 12: 1.45,
                 13: 1.42, 14: 1.42, 15: 1.65, 16: 1.40, 17: 1.40, 18: 1.15,
                 19: 1.15, 20: 1.05, 21: 1.05, 22: 1.00, 23: 1.00,
                 5: .50, 8: .08, 11: .02}.items():
        J[:, j, 1] = h
    J[:, [1, 13, 16, 18, 20, 22, 4, 7, 10], 0] = -0.18
    J[:, [2, 14, 17, 19, 21, 23, 5, 8, 11], 0] = 0.18
    t = np.arange(n)
    lift, plant = 20, 40
    contact = plant + 5
    u = np.clip((t - lift) / (plant - lift), 0, 1)
    fwd = u ** 1.3 * stride_m
    up = np.sin(np.pi * u) * 0.12
    for j, base in ((4, .50), (7, .08), (10, .02)):
        J[:, j, 1] = base + up
        J[:, j, 2] = fwd
    # 手は接地まで後ろに構え、contact で最速で前へ
    sw = np.exp(-((t - contact) / 1.5) ** 2)
    prog = np.cumsum(sw) / np.cumsum(sw)[-1]
    for w in (20, 21, 22, 23):
        J[:, w, 2] = -0.35 + prog * 1.2
    return J, lift, plant, contact, fps


def skin(J, per=8, thick=0.03):
    """骨のまわりに点を並べた、体の表面の代わり (F, n, 3)。"""
    s = np.linspace(0, 1, per)[:, None]
    ring = thick * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    return np.concatenate([J[:, None, p] * (1 - s) + J[:, None, c] * s + o for p, c in surface.BONES for o in ring], axis=1)


def filmed_serve(fps=30.0, contact=1.21, dur=1.9):
    """6m 先のサーブを、`synth_stroke` と同じ長さに切ったもの。カメラ座標で、ネットは画面の左。"""
    first = round((T_CONTACT - contact) * fps)
    J = synth_serve(fps=fps)[0][first:first + int(dur * fps)] * [1, -1, -1]
    return J - J[0, S.PELVIS] + [0, 0, 6]


def filmed(slope=0.0, shake=0.0, camera="side_right", **kw):
    """6m 先で、その場で打つ1本。床は奥へ行くほど slope だけ下がり、奥行きが1コマごとに揺れる。(関節, 正解)"""
    J, T = synth_stroke(camera=camera, **kw)
    c, s = np.array([1, slope]) / np.hypot(1, slope)
    J = J @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]).T
    J = J - J[0, S.PELVIS] + [0, 0, 6]
    return J * (1 + np.random.default_rng(0).normal(0, shake, (len(J), 1, 1))), T
