"""関節列を、計測の前に整える。時間方向の平滑化。

## 何のために平滑化するか

単一画像モデル（SAM 3D Body）はフレームごとに独立に推定するので、
フレーム間にジッタが乗る。通常の映像では「速い腕にだけ 1.9倍」程度で済んだが、
**スロー映像では致命的になる**。1フレームの実際の動きが数mmに落ちる一方、
ジッタは数cmのまま変わらないので、速度の微分がジッタだけになる。
実測（打撃・24fps再生の約10倍スロー）: 手の速度が 41 m/s の孤立ピークを出し、
接地の検出が潰れた。

GVHMR と組み合わせた関節列は、組み合わせるときにならしてある（`combine.py`）ので、この問題が無い。

## どれだけ平滑化するか

「実時間で何 fps 相当の解像度が要るか」で窓を決める。

    window = round(fps / target_fps)

サーブの連鎖判定に必要なのは 60fps 相当なので `target_fps=60`。
240fps 撮影なら 4フレーム窓（17ms）、24fps ならそのまま（窓1）。
**通常速度の映像では何も変わらない**ので、既存の結果は動かない。

平滑化は必ず**計測の前**に、関節座標に対して行う。角度や速度を出してから
平滑化すると、局面の時刻がずれる。
"""

from __future__ import annotations

import numpy as np


def window_for(fps: float, target_fps: float | None) -> int:
    """撮影fpsから平滑化の窓幅[フレーム]を決める。1 なら平滑化しない。"""
    if not target_fps or target_fps <= 0:
        return 1
    return max(1, int(round(fps / target_fps)))


def temporal_smooth(joints: np.ndarray, window: int) -> np.ndarray:
    """(F, J, 3) を時間方向に移動平均する。端は縮めた窓で処理し、長さは変えない。"""
    joints = np.asarray(joints, dtype=float)
    if window <= 1 or joints.shape[0] < 3:
        return joints
    F = joints.shape[0]
    half = window // 2
    out = np.empty_like(joints)
    csum = np.concatenate([np.zeros((1,) + joints.shape[1:]), np.cumsum(joints, axis=0)])
    for i in range(F):
        lo, hi = max(0, i - half), min(F, i + half + 1)
        out[i] = (csum[hi] - csum[lo]) / (hi - lo)
    return out


#: `smooth_pose` が当てはめる幅 [秒]。前後それぞれ。30fps では前後1コマになり、何も変わらない
STEADY_S = 0.05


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


def lowpass(x: np.ndarray, sigma_s: float, fps: float) -> np.ndarray:
    """時間方向に、幅 sigma_s 秒のガウス関数でならす (F, ...)。

    `smooth_pose` より強くならすが、速い動きの弧は縮む。ゆっくり動くものに使う。端は、そこを中心に
    折り返して延ばす。同じ値で延ばすと、動いている途中で切れたクリップの端が、内側へ引かれる。
    """
    x = np.asarray(x, dtype=float)
    r = min(int(np.ceil(3 * sigma_s * fps)), len(x) - 1)
    if r < 1:
        return x
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / (sigma_s * fps)) ** 2)
    long = np.concatenate([2 * x[:1] - x[r:0:-1], x, 2 * x[-1:] - x[-2:-r - 2:-1]])
    return np.apply_along_axis(np.convolve, 0, long, k / k.sum(), "valid")
