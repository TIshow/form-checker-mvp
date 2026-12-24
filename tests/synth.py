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
