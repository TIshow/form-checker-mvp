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


def mann_whitney_p(a: np.ndarray, b: np.ndarray) -> float:
    """順位和検定の両側 p（正規近似・同順位補正あり）。

    n が各群10以上あれば正規近似で足りる。
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 3 or nb < 3:
        return float("nan")
    both = np.concatenate([a, b])
    order = both.argsort()
    ranks = np.empty(len(both), float)
    ranks[order] = np.arange(1, len(both) + 1)
    # 同順位は平均順位に均す
    _, inv, cnt = np.unique(both, return_inverse=True, return_counts=True)
    for i, c in enumerate(cnt):
        if c > 1:
            ranks[inv == i] = ranks[inv == i].mean()
    u_a = ranks[:na].sum() - na * (na + 1) / 2
    u = min(u_a, na * nb - u_a)
    mu = na * nb / 2
    ties = sum(c ** 3 - c for c in cnt)
    n = na + nb
    var = na * nb / 12 * ((n + 1) - ties / (n * (n - 1)))
    if var <= 0:
        return float("nan")
    # 連続性補正の 0.5 は、差が小さいと |u-mu| を下回って z が負になる。
    # そのまま両側 p を出すと 1 を超える（実測 1.03）。0 で止める。
    z = max(0.0, abs(u - mu) - 0.5) / math.sqrt(var)
    return float(2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))))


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
