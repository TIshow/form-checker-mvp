"""少ない本数の比較に使う統計（issue #10）。scipy を入れていないので自前実装。結論を左右するので挙動を固定する。"""

from __future__ import annotations

import math

from analysis.stats import holm


def test_holm_is_monotonic_and_scales_smallest():
    adj = holm([0.001, 0.01, 0.04, 0.20, 0.90])
    assert adj == sorted(adj)              # 単調
    assert adj[0] == 0.005                 # 最小の p は件数倍（0.001×5）
    assert all(p <= 1.0 for p in adj)


def test_holm_ignores_nan():
    adj = holm([0.01, float("nan"), 0.5])
    assert math.isnan(adj[1])
    assert adj[0] == 0.02                  # nan を除いた2件ぶんで補正
