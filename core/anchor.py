"""接地した足を動かさないよう、体の並進を足から組み立て直す（表示用）。

## 使いどころ

**表示にだけ使う。計測には使わない。** 単一画像モデル（SAM 3D Body）は体の
並進をフレームごとに独立に推定するので、立っているだけの人が床を滑って見える
（錨の足が 10秒で 2〜5m。GVHMR は 2〜24cm）。姿勢（関節角）は並進と独立なので、
滑りは姿勢の誤りではない。計測は生の関節列で行い、局面の検出は骨盤相対・
もう片方の足相対で取るので、この処理の有無で計測値は変わらない
（`analysis.analyze_json` が計測用と表示用を分けて返す）。

## 2段階

1. **並進**を接地足から組み立て直す（推定器の並進は捨てる）。全関節に同じ
   並進を足すだけなので、骨の長さも関節角も厳密に不変
2. `pin_feet=True` のとき、接地中の足を接地した位置に**留める**。両足が
   着いているときの足どうしの相対ジッタを消し、錨の足の滑りを 0 にする。
   **ただし脛の長さと膝角を変える**——ゴルフで最大 12.5°（平均 2°）。
   だから計測には決して使わず、表示にだけ使う

接地は「最も低い足」と「それに対して静止している足」で決める。高さだけで
決めると、低く滑る打撃の踏み出しまで留めてしまい踏み出しが消える。
跳躍は再現しない（両足が浮いている間は並進を保つ）。GVHMR と同じ限界。
"""

from __future__ import annotations

import numpy as np

from .kinematics import detect_up_axis
from .skeleton import FOOT_IDS, PELVIS

#: その瞬間の最も低い足からこの高さ以内にある足を「接地している」とみなす [m]。
#: マウンドでは踏み出し足が軸足より 16cm 低く着くので、そのとき軸足は
#: 接地から外れる（もう蹴り終えている）。
CONTACT_TOL_M = 0.05


def contact_mask(joints: np.ndarray, up_ax: int, up_sign: float,
                 tol: float = CONTACT_TOL_M) -> np.ndarray:
    """(F, 4) の bool。FOOT_IDS の順で、そのフレームで接地している足の点。"""
    h = joints[:, FOOT_IDS, up_ax] * up_sign               # (F,4)
    return h <= h.min(axis=1, keepdims=True) + tol


#: 足は (足首, つま先) の2点を1つの剛体として扱う。FOOT_IDS の並びに対応。
_FEET = ((FOOT_IDS[0], FOOT_IDS[2]), (FOOT_IDS[1], FOOT_IDS[3]))   # 左, 右

#: もう片方の足に対する速さ [m/s]。これより遅ければ留め始め（ENTER）、
#: 留めた後は RELEASE を超えるまで留め続ける（ヒステリシス）。
#: 打撃の踏み出しは低く滑るように出るので、高さだけで見ると「接地」になって
#: 留められ、踏み出しが消えた。ジッタ（1cm/フレーム × 24〜30fps ≒ 0.25 m/s）と
#: 踏み出し（数 m/s）の間に閾値を置く。ENTER と RELEASE を分けるのは、
#: ジッタが閾値の前後で揺れるたびに留め直して跳ぶのを防ぐため
#: （1つの閾値だとオペラで残りの滑りが 1.4m あった）。
RELATIVE_SPEED_ENTER = 0.5
RELATIVE_SPEED_RELEASE = 1.5


def anchor_feet(joints: np.ndarray, fps: float = 30.0,
                pin_feet: bool = False) -> tuple[np.ndarray, dict]:
    """接地足から並進を組み立て直す。`pin_feet` で足をその場に留める（表示用）。

    pin_feet=False: 全関節に同じ並進。関節角は不変。足の相対ジッタは残る
    pin_feet=True : 接地中の足をピン留め。滑りは 0 になるが膝角が変わる。表示専用
    """
    J = np.asarray(joints, dtype=float)
    F = J.shape[0]
    if F < 2:
        return J.copy(), {"slide_before_m": 0.0, "slide_after_m": 0.0}

    up_ax, up_sign = detect_up_axis(J)
    P = J - J[:, PELVIS:PELVIS + 1]                          # 骨盤相対の姿勢
    foot_h = np.stack([(J[:, list(ids), up_ax] * up_sign).min(1) for ids in _FEET], 1)  # (F,2)
    lowest = foot_h.argmin(1)                                # 各フレームの錨
    foot_c = np.stack([P[:, list(ids)].mean(1) for ids in _FEET], 1)   # (F,2,3) 骨盤相対の足の中心
    # 静止判定に使う相対位置は 3フレームで均す。ジッタは1フレームおきに向きを
    # 変えるので、生の差分だと静止している足でも ENTER を超えて留められない
    # （オペラで両足静止なのに滑りが 74cm 残った）。
    rel = foot_c[:, 1] - foot_c[:, 0]
    if F >= 3:
        rel = np.stack([rel[:1, :].mean(0)] + [rel[max(0, i - 1):i + 2].mean(0) for i in range(1, F - 1)] + [rel[-1:].mean(0)])

    def wanted(t: int, locked_now: dict) -> list[int]:
        a = int(lowest[t]); o = 1 - a
        if t == 0:
            near = foot_h[t, o] <= foot_h[t, a] + CONTACT_TOL_M
            return [a, o] if near else [a]
        speed = np.linalg.norm(rel[t] - rel[t - 1]) * fps
        if o in locked_now:      # 留め中: 速くなるか高く上がるまで留め続ける
            keep = speed < RELATIVE_SPEED_RELEASE and foot_h[t, o] <= foot_h[t, a] + 2 * CONTACT_TOL_M
        else:                    # 留め始め: 近くて静止
            keep = speed < RELATIVE_SPEED_ENTER and foot_h[t, o] <= foot_h[t, a] + CONTACT_TOL_M
        return [a, o] if keep else [a]

    out = np.empty_like(J)
    out[0] = J[0]
    locked: dict[int, np.ndarray] = {k: out[0, list(_FEET[k])].copy() for k in wanted(0, {})}

    for t in range(1, F):
        want = wanted(t, locked)
        common = [k for k in want if k in locked]
        if common:
            T = np.mean([locked[k].mean(0) - P[t, list(_FEET[k])].mean(0) for k in common], axis=0)
        else:
            T = out[t - 1, PELVIS].copy()
            prev_floor = (out[t - 1, FOOT_IDS, up_ax] * up_sign).min()
            now_floor = ((P[t, FOOT_IDS] + T)[:, up_ax] * up_sign).min()
            if now_floor < prev_floor:
                T[up_ax] += (prev_floor - now_floor) * up_sign
        A = P[t] + T
        if pin_feet:
            for k in common:
                ids = list(_FEET[k])
                A[ids] += locked[k].mean(0) - A[ids].mean(0)
        for k in want:
            if k not in locked:
                locked[k] = A[list(_FEET[k])].copy()
        for k in list(locked):
            if k not in want:
                del locked[k]
        out[t] = A

    def slide(X):
        """錨の足（各フレームで最も低い足）が、錨のまま動いた水平距離の合計。"""
        hz = [a for a in (0, 1, 2) if a != up_ax]
        total = 0.0
        for t in range(1, F):
            if lowest[t] == lowest[t - 1]:
                ids = list(_FEET[int(lowest[t])])
                total += float(np.linalg.norm((X[t, ids] - X[t - 1, ids]).mean(0)[hz]))
        return total

    return out, {"method": "pin_feet" if pin_feet else "translation_only",
                 "slide_before_m": slide(J), "slide_after_m": slide(out)}


# -- 三脚で撮った映像: 足が止まっているかを、高さではなく映像で決める --------------------
#: 左右の脚 (股, 膝, 足首, つま先)
LEGS = ((1, 4, 7, 10), (2, 5, 8, 11))
#: 足の映像上の位置がこの幅 [m] に、この秒数以上収まっていれば「止まっている」
STILL_M, STILL_S = 0.06, 0.17
#: 止めた足を、区間の前後で徐々に寄せて戻す時間 [秒]。これより短い切れ目では、足は床を離れていないとみなす
EASE_S = 0.1
#: 足の向きを決めるときの、つま先の位置の信用できる幅 [m]。画面の横方向と、奥行き
SEEN_M, DEPTH_M = 0.025, 0.15
#: 足の向きを1°変えるのに見合う、映像とのずれ [秒]。幅いっぱいのずれが、この時間続いたのと同じ重さ
TURN_COST_S = 0.02
#: 体の並進を決めるときの重み。止まっている足が置き場所からずれないことを 1 とする。骨盤が復元の位置に従う強さ、
#: 骨盤の動きの滑らかさ（横・縦・奥行き）、続いている区間の足が同じ場所にある強さ（奥行きだけ）
FOLLOW, SMOOTH, SAME = 0.3, (1.0, 1.0, 2.0), 10.0


def _still_runs(points: list[np.ndarray], n: int, tol: float) -> list[tuple[int, int]]:
    """points のどれか (F,2) が幅 tol に収まり続ける、n コマ以上の区間 [a, b)。長いものから取り、重ねない。"""
    F, found = len(points[0]), []
    for p in points:
        for a in range(F):
            lo = hi = p[a]
            b = a
            while b < F:
                lo, hi = np.minimum(lo, p[b]), np.maximum(hi, p[b])
                if (hi - lo).max() > tol:
                    break
                b += 1
            if b - a >= n:
                found.append((a, b))
    used, out = np.zeros(F, bool), []
    for a, b in sorted(found, key=lambda r: r[0] - r[1]):
        free = [i for i in range(a, b) if not used[i]]
        if len(free) >= n and free[-1] - free[0] == len(free) - 1:
            used[free] = True
            out.append((free[0], free[-1] + 1))
    return sorted(out)


def bend_leg(out: np.ndarray, leg: tuple[int, ...], move: np.ndarray) -> None:
    """足首を move だけ動かし、膝の曲げで合わせる。骨の長さと膝の向きは変えない。"""
    h, k, a, toe = leg
    m = np.abs(move).sum(1) > 0
    H, K, A = out[m, h], out[m, k], out[m, a]
    thigh, shin = np.linalg.norm(K - H, axis=1), np.linalg.norm(A - K, axis=1)
    v = A + move[m] - H
    reach = np.linalg.norm(v, axis=1)
    u = v / reach[:, None]
    reach = np.clip(reach, np.abs(thigh - shin) + 1e-3, (thigh + shin) * 0.999)
    along = (thigh ** 2 - shin ** 2 + reach ** 2) / (2 * reach)
    side = (K - H) - ((K - H) * u).sum(1, keepdims=True) * u
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
    ankle = H + u * reach[:, None]
    out[m, k] = H + u * along[:, None] + side * np.sqrt(np.maximum(thigh ** 2 - along ** 2, 0))[:, None]
    out[m, toe] += ankle - A
    out[m, a] = ankle


def _on_video(joints: np.ndarray) -> np.ndarray:
    """関節の映像上の位置を、骨盤の奥行きでの長さ [m] に直したもの (F,24,2)。"""
    return joints[..., :2] / joints[..., 2:] * np.median(joints[:, PELVIS, 2])


def still_feet(joints: np.ndarray, fps: float) -> list[tuple[int, int, int]]:
    """映像の上で足が止まっている区間 (左0・右1, 始め, 終わりの次)。joints はカメラ座標（+Z が奥）。

    足の真ん中か、つま先が止まっていればよい。かかとだけが上がっていく間も、足は床に着いている。
    """
    p = _on_video(np.asarray(joints, dtype=float))
    return [(k, a, b) for k, (_, _, ankle, toe) in enumerate(LEGS)
            for a, b in _still_runs([p[:, [ankle, toe]].mean(1), p[:, toe]], max(3, round(STILL_S * fps)), STILL_M)]


def _pivot(ankle: np.ndarray, toe: np.ndarray) -> float:
    """足首とつま先を結ぶ線の上で、映像でいちばん動いていない点。1 が足首、0 がつま先。(n,2) は映像上の位置 [m]。

    かかとが上がるときはつま先、つま先が上がるときは足首が残る。足の真ん中で止めると、残っているはずの
    つま先まで滑る（実際の1本で 8cm）。どちらも動かないときは決められないので、真ん中にする。
    """
    d, t = ankle - toe, toe - toe.mean(0)
    d = d - d.mean(0)
    unsure = len(d) * 0.01 ** 2
    return float(np.clip((0.5 * unsure - (t * d).sum()) / ((d * d).sum() + unsure), 0, 1))


def _spread(F: int, runs: list[tuple[int, int, int]], values: list[np.ndarray], leg: int, fps: float) -> np.ndarray:
    """その脚の区間ごとの値 (F, n) を1本につなぐ。区間の外は 0 で、前後の EASE_S 秒で徐々に寄せて戻す。

    区間が続いているところでは、両方の値をなめらかに入れ替える。
    """
    ease = max(1, round(EASE_S * fps))
    total, weight, t = np.zeros((F, values[0].shape[1])), np.zeros(F), np.arange(F)
    for (k, a, b), v in zip(runs, values):
        if k == leg:
            near = np.clip(t, a, b - 1)
            w = np.clip(1 - np.abs(t - near) / (ease + 1), 0, 1)
            w = w * w * (3 - 2 * w)
            total, weight = total + v[near] * w[:, None], weight + w
    return total / np.maximum(weight, 1)[:, None]


def pull_feet(out: np.ndarray, runs: list[tuple[int, int, int]], gaps: list[np.ndarray], fps: float) -> None:
    """区間ごとに、足首を gaps[i] (F,3) だけ動かし、膝の曲げで合わせる。"""
    for k, leg in enumerate(LEGS):
        if runs:
            bend_leg(out, leg, _spread(len(out), runs, gaps, k, fps))


def _seen_heading(flat: np.ndarray, heading: np.ndarray, fps: float) -> np.ndarray:
    """着いている足の、上から見た向き [rad] を、映像で見える分だけ変える。flat は上から見た足の長さ [m]。

    足が画面と平行に近いと、向きは映像にほとんど表れない（30°回っても、見える長さは13%しか変わらない）。
    そのため復元は、動いていない足を 40〜60° 回すことがある（実際の6本のうち4本の前足）。向きを変えると
    損をするようにして、映像とのずれが小さいうちは止めておく。つま先を軸に本当に回ったときは、付いていく。
    """
    grid = np.radians(np.arange(0, 360, 2.0))
    off = flat[:, None] * (np.exp(1j * grid) - np.exp(1j * heading)[:, None])       # 実部が画面の横、虚部が奥行き
    cost = ((off.real / SEEN_M) ** 2 + (off.imag / DEPTH_M) ** 2) / fps
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (grid[:, None] - grid))))) * TURN_COST_S
    best, back = cost[0], []
    for c in cost[1:]:                                                              # 動的計画法
        reach = best[:, None] + turn
        back.append(reach.argmin(0))
        best = reach.min(0) + c
    path = [int(best.argmin())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    half = round(EASE_S / 2 * fps)
    held = np.pad(np.unwrap(grid[path[::-1]]), half, mode="edge")
    return np.convolve(held, np.ones(2 * half + 1) / (2 * half + 1), "valid")


def _hold_heading(P: np.ndarray, runs: list[tuple[int, int, int]], fps: float) -> None:
    """着いている間の足の向きを、`_seen_heading` に直す。"""
    planted: list[tuple[int, int, int]] = []                # 続いている区間は、1つにまとめる
    for k, a, b in sorted(runs):
        if planted and planted[-1][0] == k and a - planted[-1][2] <= EASE_S * fps:
            planted[-1] = (k, planted[-1][1], b)
        else:
            planted.append((k, a, b))
    turns = []
    for k, a, b in planted:
        d = P[:, LEGS[k][3]] - P[:, LEGS[k][2]]
        heading, t = np.arctan2(d[:, 2], d[:, 0]), np.zeros((len(P), 1))
        t[a:b, 0] = np.angle(np.exp(1j * (_seen_heading(np.hypot(d[a:b, 0], d[a:b, 2]), heading[a:b], fps) - heading[a:b])))
        turns.append(t)
    for k, (_, _, ankle, toe) in enumerate(LEGS):
        t = _spread(len(P), planted, turns, k, fps)[:, 0]
        x, y, z = (P[:, toe] - P[:, ankle]).T
        P[:, toe] = P[:, ankle] + np.c_[x * np.cos(t) - z * np.sin(t), y, x * np.sin(t) + z * np.cos(t)]


def pin_feet_by_video(joints: np.ndarray, fps: float = 30.0,
                      runs: list[tuple[int, int, int]] | None = None) -> np.ndarray | None:
    """映像で止まっている足を、3Dでも止める（表示用）。止まっている足が無ければ None。

    joints はカメラ座標（+Z が奥）で、**カメラが動いていない**こと。runs は `still_feet` の区間。渡さなければ
    joints から求める（ならした関節列では短い接地を見落とすので、ならす前のものから求めて渡す）。

    `anchor_feet` は「低い足＝着いている足」とみなすが、奥行きが1コマごとに十数 cm 揺れる
    復元では高さも狂い、浮いた足を留めて着いた足のほうを動かすことがあった
    （バックハンドで、止まっている足が 19cm 動いた）。映像上の位置は正確なので、そちらで決める。

    まず足の向きを止め（`_hold_heading`）、体の並進を最小二乗で解き、残りは膝の曲げで合わせる。
    骨の長さは変わらない。膝角と足の向きは変わるので、計測には使わない。
    """
    J = np.asarray(joints, dtype=float)
    F, P = len(J), J - J[:, :1]
    if F < 3:
        return None
    runs, seen = still_feet(J, fps) if runs is None else runs, _on_video(J)
    if not runs:
        return None
    _hold_heading(P, runs, fps)
    feet, usual = [], []                                    # 区間ごとの、床に残っている点と、復元が示すその場所
    for k, a, b in runs:
        ankle, toe = LEGS[k][2:]
        w = _pivot(seen[a:b, ankle], seen[a:b, toe])
        feet.append(w * P[:, ankle] + (1 - w) * P[:, toe])
        usual.append(np.median(w * J[a:b, ankle] + (1 - w) * J[a:b, toe], axis=0))

    # 切れ目なく続く区間のあいだで、足は床を離れていない。奥行きは映像から決まらず、別々に解くと跳ぶ
    same = [(i, j) for i, (k, _, b) in enumerate(runs) for j, (m, a, _) in enumerate(runs)
            if k == m and 0 <= a - b <= EASE_S * fps]
    # 未知数は [各コマの骨盤, 各区間の足の置き場所]。次のずれの二乗和を最小にする
    #   止まっている足は、置き場所から動かない（1）
    #   置き場所と骨盤は、復元した位置の近くにある（1 と FOLLOW）
    #   骨盤は滑らかに動く（SMOOTH）。弱くすると、足を離すたびに体が跳ねる（0.3 で1コマ 7cm。1.0 で映像と同じ 3cm）
    N, i = F + len(runs), np.arange(F)
    bend = np.diff(np.eye(F), 2, axis=0)
    still = np.zeros((F, len(runs)))
    for r, (_, a, b) in enumerate(runs):
        still[a:b, r] = 1
    move, spot = np.zeros((F, 3)), np.zeros((len(runs), 3))
    for ax, smooth in enumerate(SMOOTH):
        A = np.zeros((N, N))
        A[:F, :F] = smooth ** 2 * bend.T @ bend
        A[i, i] += FOLLOW ** 2 + still.sum(1)
        A[:F, F:], A[F:, :F] = -still, -still.T
        A[range(F, N), range(F, N)] = 2 * still.sum(0)
        off = still * np.array(feet)[..., ax].T
        want = np.r_[FOLLOW ** 2 * J[:, PELVIS, ax] - off.sum(1), off.sum(0) + still.sum(0) * np.array(usual)[:, ax]]
        if ax == 2:
            for a, b in same:
                A[np.ix_([F + a, F + b], [F + a, F + b])] += SAME ** 2 * np.array([[1, -1], [-1, 1]])
        x = np.linalg.solve(A, want)
        move[:, ax], spot[:, ax] = x[:F], x[F:]

    out = P + move[:, None]
    pull_feet(out, runs, [s - (foot + move) for s, foot in zip(spot, feet)], fps)
    return out
