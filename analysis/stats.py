"""2つの群の差が、偶然で説明できるかを調べる検定。numpy だけで書いてある（scipy は入れていない）。"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

#: これより組み合わせが多ければ、全列挙をやめて乱数で近似する
MAX_EXACT = 20000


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


def holm(pvals: list[float]) -> list[float]:
    """Holm 法で多重比較を補正する。

    指標を10個近く並べて差を探せば、偶然どれかに差が出る。補正しない p を
    そのまま「差がある」と読むと、無い関係を報告することになる。
    """
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvals[i])
    out = [float("nan")] * len(pvals)
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (len(order) - rank) * pvals[i])
        prev = max(prev, adj)          # 単調性を保つ
        out[i] = prev
    return out
