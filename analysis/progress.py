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
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

import domains
from core import detect_up_axis
from core.skeleton import FOOT_IDS, PELVIS
from domains.base import short

ALPHA = 0.05
#: これより組み合わせが多ければ、全列挙をやめて乱数で近似する
MAX_EXACT = 20000
#: 測れなかった本がこの割合を超えた指標は比べない。手が体に隠れた打球だけが抜けるなど、
#: 残ったものの平均は偏っている
MAX_MISSING = 0.2

CHANGED, WITHIN, TOO_FEW, NO_DATA = "changed", "within_noise", "too_few", "no_data"

#: 関節列のファイル名の頭 -> 復元の手法。人に見せる名前で、同じ手法どうしだけを比べるための印でもある
METHODS = {"gs": "GVHMR + SAM 3D Body", "gv": "GVHMR", "s3": "SAM 3D Body"}
#: カメラ座標（+Z が奥、上が -Y）で書いてあるもの。GVHMR だけのものは世界座標（上が +Y）
IN_CAMERA = ("gs", "s3")


def kind_of_file(joints: str | Path) -> str:
    """関節列のファイル名の頭。例: gs_joints.npy なら gs。"""
    return Path(joints).name.split("_")[0]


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


def unreliable(domain: str, view: str | None, method: str | None) -> set[str]:
    """撮る向きか復元の手法のせいで、計算はできても当てにならない指標。人に見せない。"""
    d = domains.get(domain)
    return {*getattr(d, "unreliable_by_view", {}).get(view, ()), *getattr(d, "unreliable_by_method", {}).get(method, ())}


def progress_metrics(domain: str, view: str | None, method: str | None = None) -> list[str]:
    """比べる指標。"""
    d, skip = domains.get(domain), unreliable(domain, view, method)
    return [k for k in getattr(d, "progress_metrics", None) or d.headline if k not in skip]


def comparable(before: dict, after: dict) -> list[str]:
    """比べてはいけない理由。空なら比べてよい。文はそのままレポートに出る。"""
    d, e = domains.get(before["domain"]), domains.get(after["domain"])
    if d is not e:
        return [f"競技が違います（前回 {short(d.label)}、今回 {short(e.label)}）"]
    why = []
    for key, name in (("view", "撮る向き"), ("method", "3D復元の手法"), ("fps", "撮影フレームレート")):
        x, y = before.get(key), after.get(key)
        if x != y:
            if key == "view":
                x, y = (short(d.views.get(v, str(v))) for v in (x, y))
            why.append(f"{name}が違います（前回 {x}、今回 {y}）")
    odd = _odd_sides(before, after, d.side_key)
    if odd:
        why.append(f"左右の判定がほかと逆のものが混ざっています（{odd}）。3D復元か検出の失敗の疑いがあります")
    return why


def _odd_sides(before: dict, after: dict, key: str | None) -> str:
    """利き側の判定が多数と違うもの。「今回の2・4本目」の形。無ければ空。"""
    if key is None:
        return ""
    sides = {name: [s["metrics"].get(key) for s in ses["swings"]]
             for name, ses in (("前回", before), ("今回", after))}
    usual = Counter(x for v in sides.values() for x in v).most_common(1)[0][0]
    odd = {name: [str(i) for i, x in enumerate(v, 1) if x != usual] for name, v in sides.items()}
    return "、".join(f"{name}の{'・'.join(nums)}本目" for name, nums in odd.items() if nums)


def _values(session: dict, key: str) -> np.ndarray:
    v = [s["metrics"].get(key) for s in session["swings"]]
    return np.array([x for x in v if isinstance(x, (int, float)) and math.isfinite(x)], float)


def compare(before: dict, after: dict) -> dict:
    """2回ぶんの記録を比べる。`before["focus"]` があればそれをテーマとして扱う。"""
    why = comparable(before, after)
    if why:
        return {"comparable": False, "reasons": why, "rows": []}

    focus, rows = _rows(before, before, after)
    for r in rows:
        a, b = np.array(r["before"]), np.array(r["after"])
        r["diff"] = float(b.mean() - a.mean()) if len(a) and len(b) else None
        seen = all(len(v) >= (1 - MAX_MISSING) * len(ses["swings"]) for v, ses in ((a, before), (b, after)))
        r["p"] = permutation_p(a, b) if seen and len(a) >= 2 and len(b) >= 2 else None
        r["verdict"] = None if seen else NO_DATA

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
        if r["verdict"] == NO_DATA:
            continue
        if r["p"] is None or smallest_p(na, nb) * family > ALPHA:
            r["verdict"] = TOO_FEW
        else:
            r["verdict"] = CHANGED if r["p_adjusted"] <= ALPHA else WITHIN
    rows.sort(key=lambda r: not r["focus"])
    return {"comparable": True, "reasons": [], "focus": focus, "rows": rows}


def first(session: dict) -> dict:
    """最初の1回の表。比べる相手がいないので、差も判定も付けない。"""
    focus, rows = _rows(session, None, session)
    rows.sort(key=lambda r: not r["focus"])
    return {"comparable": True, "reasons": [], "focus": focus, "rows": rows}


def table(session: dict) -> list[dict]:
    """指標ごとに、1本ずつの値を並べた表。測れなかった本は None。

    比べる指標の後ろに、1本を見るときだけの指標（`detail_metrics`）を足す。どの本でも測れなかった指標は出さない。
    """
    d = domains.get(session["domain"])
    skip = unreliable(session["domain"], session["view"], session["method"])
    keys = [*progress_metrics(session["domain"], session["view"], session["method"]),
            *(k for k in getattr(d, "detail_metrics", ()) if k not in skip)]
    rows = []
    for k in keys:
        label, unit, digits, note = d.metric_labels.get(k, (k, "", 2, ""))
        values = [v if isinstance(v := s["metrics"].get(k), (int, float)) and math.isfinite(v) else None
                  for s in session["swings"]]
        if any(v is not None for v in values):
            rows.append({"key": k, "label": label, "unit": unit, "digits": digits, "note": note, "mine": values})
    return rows


def _rows(themed: dict, before: dict | None, after: dict) -> tuple[str | None, list[dict]]:
    """(テーマ, 指標ごとの行)。テーマは `themed` の回に決めてあったもの。"""
    d = domains.get(after["domain"])
    keys = progress_metrics(after["domain"], after.get("view"), after.get("method"))
    focus = themed.get("focus") if themed.get("focus") in keys else None
    rows = []
    for k in keys:
        a, b = _values(before, k) if before else np.array([]), _values(after, k)
        label, unit, digits, note = d.metric_labels.get(k, (k, "", 2, ""))
        rows.append({"key": k, "label": label, "unit": unit, "digits": digits, "note": note,
                     "focus": k == focus, "before": a.tolist(), "after": b.tolist(),
                     "before_mean": float(a.mean()) if len(a) else None,
                     "after_mean": float(b.mean()) if len(b) else None})
    return focus, rows


def representative(session: dict, keys: list[str]) -> int:
    """その日の「いつもの1本」。各指標の中央値に最も近いスイングの番号。

    測れなかった項目があるスイングは、姿勢の絵も崩れているので、ほかに無いときだけ選ぶ。
    """
    def table(keys):
        return np.array([[s["metrics"].get(k) if isinstance(s["metrics"].get(k), (int, float)) else np.nan
                          for k in keys] for s in session["swings"]], float)

    T = table(keys)
    spread = np.nanstd(T, axis=0)
    z = np.nansum(np.abs(T - np.nanmedian(T, axis=0)) / np.where(spread > 0, spread, np.inf), axis=1)
    lost = np.isnan(table(domains.get(session["domain"]).headline)).sum(axis=1)
    return int(np.lexsort((z, lost))[0])


def pose_images(joints: np.ndarray, frames: dict[str, int]) -> dict[str, list]:
    """局面ごとの姿勢を、**撮ったカメラから見た**平面図 (24,2) にする。x は画像の右、y は上 [m]。

    体の向きや利き側から視点を推測しない。推測は競技と向きごとに書き分けが要り、
    間違えると左右が逆の絵になる。使っている2つの復元は、どちらも右手系で +Z が
    カメラの奥を向くので、上が −Y なら +X が画像の右、上が +Y なら左になる。

    - SAM 3D Body: カメラ座標そのもの
    - GVHMR: 重力とカメラの視線で座標を決める。固定カメラなら水平の向きが揃う
      （同じ動画の SAM 3D Body とのずれは、ゴルフ・投球・オペラで中央値 0.6〜2.5°）

    別の角度からは描かない。単眼では弱い奥行きの推定を、そのまま見せることになる。
    """
    ax, sg = detect_up_axis(joints)
    if ax != 1:
        raise ValueError("上下が Y 軸でない復元は、カメラの向きが分からないので描けません")
    out = {}
    for name, f in frames.items():
        x, y = -sg * joints[f, :, 0], sg * joints[f, :, 1]
        out[name] = np.stack([x - x[PELVIS], y - y[FOOT_IDS].min()], -1).round(3).tolist()
    return out
