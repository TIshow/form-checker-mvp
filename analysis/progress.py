"""前回と今回を比べ、**ばらつきを超えて変わった量だけ**を「変わった」と言う（issue 021 段階 4）。

## なぜ1本どうしを比べないのか

同じ人が続けて打っても数字は毎回動く。1本ずつ比べると、その揺れがそのまま
「上達」や「悪化」に見える。だから1回につき複数本を撮り、群どうしで比べる。

## 判定

平均の差に対する**並べ替え検定**（正規分布を仮定しない。少ない本数でも厳密）。

- **テーマ**: 前回のうちに決めた1つの指標。単独で判定する
- それ以外: まとめて Holm 法で補正する。指標を並べて差を探せば、偶然どれかに
  差が出るため

テーマを後から選ぶと「差が出たものをテーマと呼ぶ」ことになるので、前回の記録に
書かれていたものだけをテーマとして扱う。

## 言わないこと

- **良くなった／悪くなった**とは言わない。増えた・減っただけを出し、意味づけは
  コーチがする（根拠の無い閾値を置かない。domains/README）
- 同じ日の中のばらつきしか見ていない。**カメラの置き方の違い**は、この検定では
  見抜けない。撮り方が揃っていない組は `comparable()` が比較自体を断る
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

import domains
from core import detect_up_axis
from core.skeleton import FOOT_IDS, L_HIP, PELVIS, R_HIP

ALPHA = 0.05
#: これより組み合わせが多ければ、全列挙をやめて乱数で近似する
MAX_EXACT = 20000

CHANGED, WITHIN, TOO_FEW, NO_DATA = "changed", "within_noise", "too_few", "no_data"


def permutation_p(a, b, seed: int = 0) -> float:
    """平均の差の両側並べ替え検定。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.concatenate([a, b])
    n, k = len(x), len(a)
    obs = abs(a.mean() - b.mean())
    total = x.sum()

    def diff(sum_a):
        return np.abs(sum_a / k - (total - sum_a) / (n - k))

    if math.comb(n, k) <= MAX_EXACT:
        sums = np.array([x[list(c)].sum() for c in combinations(range(n), k)])
        return float((diff(sums) >= obs - 1e-12).mean())
    rng = np.random.default_rng(seed)
    sums = np.array([x[rng.permutation(n)[:k]].sum() for _ in range(MAX_EXACT)])
    return float(((diff(sums) >= obs - 1e-12).sum() + 1) / (MAX_EXACT + 1))


def smallest_p(na: int, nb: int) -> float:
    """この本数で出うる最小の p。これが基準を超えていたら、何が起きても判定できない。"""
    return (2 if na == nb else 1) / math.comb(na + nb, na)


def progress_metrics(domain: str, view: str | None) -> list[str]:
    """比べる指標。撮る向きのせいで測れない量は外す。"""
    d = domains.get(domain)
    keys = getattr(d, "progress_metrics", None) or d.headline
    skip = getattr(d, "unreliable_by_view", {}).get(view, ())
    return [k for k in keys if k not in skip]


def comparable(before: dict, after: dict) -> list[str]:
    """比べてはいけない理由。空なら比べてよい。"""
    why = []
    for key, name in (("domain", "競技"), ("view", "撮る向き"), ("method", "3D復元の手法"),
                      ("fps", "撮影フレームレート")):
        if before.get(key) != after.get(key):
            why.append(f"{name}が違います（前回 {before.get(key)}、今回 {after.get(key)}）")
    sides = {s["metrics"].get("lead_side") for v in (before, after) for s in v["swings"]}
    if len(sides) > 1:
        why.append("左右の判定がスイングによって食い違っています（復元か検出の失敗の疑い）")
    return why


def _values(session: dict, key: str) -> np.ndarray:
    v = [s["metrics"].get(key) for s in session["swings"]]
    return np.array([x for x in v if isinstance(x, (int, float)) and math.isfinite(x)], float)


def compare(before: dict, after: dict) -> dict:
    """2回ぶんの記録を比べる。`before["focus"]` があればそれをテーマとして扱う。"""
    why = comparable(before, after)
    if why:
        return {"comparable": False, "reasons": why, "rows": []}

    d = domains.get(before["domain"])
    keys = progress_metrics(before["domain"], before.get("view"))
    focus = before.get("focus") if before.get("focus") in keys else None
    rows = []
    for k in keys:
        a, b = _values(before, k), _values(after, k)
        label, unit, digits, note = d.metric_labels.get(k, (k, "", 2, ""))
        row = {"key": k, "label": label, "unit": unit, "digits": digits, "note": note,
               "focus": k == focus, "before": a.tolist(), "after": b.tolist(),
               "before_mean": float(a.mean()) if len(a) else None,
               "after_mean": float(b.mean()) if len(b) else None,
               "diff": float(b.mean() - a.mean()) if len(a) and len(b) else None,
               "p": permutation_p(a, b) if len(a) >= 2 and len(b) >= 2 else None}
        rows.append(row)

    others = sorted((r for r in rows if not r["focus"] and r["p"] is not None), key=lambda r: r["p"])
    prev = 0.0
    for rank, r in enumerate(others):
        prev = max(prev, min(1.0, (len(others) - rank) * r["p"]))
        r["p_adjusted"] = prev
    for r in rows:
        if r["focus"]:
            r["p_adjusted"] = r["p"]
        family = 1 if r["focus"] else max(len(others), 1)
        na, nb = len(r["before"]), len(r["after"])
        if not na or not nb:
            r["verdict"] = NO_DATA
        elif r["p"] is None or smallest_p(na, nb) * family > ALPHA:
            r["verdict"] = TOO_FEW
        else:
            r["verdict"] = CHANGED if r["p_adjusted"] <= ALPHA else WITHIN
    rows.sort(key=lambda r: not r["focus"])
    return {"comparable": True, "reasons": [], "focus": focus, "rows": rows}


def representative(session: dict, keys: list[str]) -> int:
    """その日の「いつもの1本」。各指標の中央値に最も近いスイングの番号。"""
    table = np.array([[s["metrics"].get(k) if isinstance(s["metrics"].get(k), (int, float)) else np.nan
                       for k in keys] for s in session["swings"]], float)
    med = np.nanmedian(table, axis=0)
    spread = np.nanstd(table, axis=0)
    z = np.abs(table - med) / np.where(spread > 0, spread, np.inf)
    return int(np.nansum(z, axis=1).argmin())


def pose_images(joints: np.ndarray, frames: dict[str, int], view: str | None) -> dict[str, list]:
    """局面ごとの姿勢を、撮った向きから見た平面図 (24,2) にする。x は右、y は上 [m]。

    描くのは**撮った向きだけ**。別の角度から見た絵は、単眼では弱い奥行きの推定を
    そのまま見せることになる。
    """
    ax, sg = detect_up_axis(joints)
    hz = [a for a in (0, 1, 2) if a != ax]
    # web/skeleton.js の toDisplay と同じ: 上を反転するなら水平の1軸も反転（鏡像を防ぐ）
    P = np.stack([joints[..., hz[0]] * sg, joints[..., ax] * sg, joints[..., hz[1]]], axis=-1)
    right = (P[:, R_HIP] - P[:, L_HIP])[frames.get("address", 0)]
    ang = math.atan2(right[2], right[0])
    c, s = math.cos(-ang), math.sin(-ang)
    x, z = P[..., 0] * c - P[..., 2] * s, P[..., 0] * s + P[..., 2] * c
    out = {}
    for name, f in frames.items():
        # 人は -Z を向く。正面から見ると本人の右が画像の左に来る
        h = -z[f] if view == "down_the_line" else -x[f]
        v = P[f, :, 1] - P[f, FOOT_IDS, 1].min()
        out[name] = np.stack([h - h[PELVIS], v], -1).round(3).tolist()
    return out
