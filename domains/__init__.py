"""競技ドメインのレジストリ。

1つのリポジトリで複数の競技を扱う。共有するのは core/（計測）と
保存・比較・表示で、競技ごとに違うのは局面・指標・判定だけ。

    import domains
    d = domains.get("golf_swing")
    domains.names()        # -> ['tennis_serve', 'golf_swing', ...]

何が測れて何を判定するかは `domains/README.md`。

新しい競技を足すときは `NotImplementedDomain` を継承し、
`measure` まで書いて `judge` は空のまま出すこと。根拠のない閾値を
置くより、判定しない方が常に良い（`domains/base.py` を読むこと）。
"""

from __future__ import annotations

from importlib import import_module

from .baseball_pitch import BaseballPitch
from .baseball_swing import BaseballSwing
from .golf_swing import GolfSwing
from .opera_posture import OperaPosture
from .tennis_serve import TennisServe
from .tennis_stroke import TennisBackhand, TennisForehand

#: 既定のドメイン。既存の呼び出しが引数なしで動くようにするため。
DEFAULT = "tennis_serve"

_REGISTRY = {d.name: d for d in (
    TennisServe(), TennisForehand(), TennisBackhand(),
    GolfSwing(), BaseballPitch(), BaseballSwing(), OperaPosture(),
)}

__all__ = ["get", "names", "evidence", "DEFAULT", "TennisServe", "TennisForehand", "TennisBackhand",
           "GolfSwing", "BaseballPitch", "BaseballSwing", "OperaPosture"]


def get(name: str | None = None):
    """名前でドメインを引く。"""
    key = name or DEFAULT
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"未知のドメイン {key!r}。使えるのは: {', '.join(_REGISTRY)}"
        ) from None


def names() -> list[str]:
    return list(_REGISTRY)


def evidence(name: str) -> tuple[list[dict], dict]:
    """根拠表（`domains/<競技>_evidence.py`）と、出典の一覧。まだ無い競技なら空。"""
    try:
        table = import_module(f".{name}_evidence", __name__)
    except ModuleNotFoundError:
        return [], {}
    return list(table.EVIDENCE), getattr(table, "PAPERS", {})
