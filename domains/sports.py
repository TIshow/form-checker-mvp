"""動画から1回ずつの動作を見つけて記録する、スポーツの一覧。アップロードの画面では、この中から選ぶ。

測り方は `domains/<競技>.py`、見つける手順は `pipeline/strokes.py`。ここに書くのは、スポーツごとに違うところだけ。

足すときは、`domains/<競技>.py` を実際の映像と見比べてから、下の表に1つ加える。画面の説明（撮り方と、向きの図）は
`web/upload.js` にある。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

import domains
from domains.baseball_pitch import pitch_of
from domains.tennis_stroke import stroke_of

#: 撮る向き。どのスポーツでも、この3つから選ぶ
VIEWS = {"side": "横", "front": "前", "behind": "後ろ"}


@dataclass(frozen=True)
class Kind:
    """見つける動作の1種類。"""
    domain: str                     # どの競技として記録するか（`domains.get` の名前）
    label: str                      # 人に見せる短い名前
    before: float                   # 揃える瞬間（打点、リリース）の前と後ろに、何秒切り出すか
    after: float
    tall: float = 4.6               # 一覧の小さな動画に写す高さ。胴の長さの何倍か
    over: float = 0.45              # そのうち、胴の真ん中より上の割合


@dataclass(frozen=True)
class Sport:
    label: str
    kinds: dict[str, Kind]
    #: 打球音で時刻を決めるか。しないなら、腕がいちばん速いところを探し、細かい時刻は3Dの動きから決める
    by_sound: bool
    #: 1人が続けてできる、最短の間隔 [秒]。1回を二重に拾わないため
    gap_s: float
    #: 3Dの動きから、どの競技として記録するか。(関節列, 利き手, 揃える瞬間のコマ) -> 競技の名前。決められなければ None
    which: Callable[[np.ndarray, str, float], str | None]
    #: 決められなかったときに、人に伝えること。「…ので外しました」と続く
    unsure: str

    @property
    def one(self) -> str:
        return domains.get(self.about(None).domain).one

    @property
    def unit(self) -> str:
        return domains.get(self.about(None).domain).unit

    def about(self, kind: str | None) -> Kind:
        """種類の中身。見分けられなかった動作（None）は、先頭の種類と同じに扱う。"""
        return self.kinds[kind] if kind else next(iter(self.kinds.values()))

    def measurable(self, view: str) -> list[str]:
        """その向きから撮った動画で測れる競技。"""
        return [k.domain for k in self.kinds.values() if view in domains.get(k.domain).views]


SPORTS = {
    "tennis": Sport("テニス", {
        "forehand": Kind("tennis_forehand", "フォア", 1.2, 0.6),
        "backhand": Kind("tennis_backhand", "バック", 1.2, 0.6),
        "overhead": Kind("tennis_serve", "サーブ", 2.4, 1.0, tall=6.0, over=0.56),       # 構えから。伸ばした手の先のラケットまで。スマッシュも入る
    }, by_sound=True, gap_s=1.0, which=stroke_of, unsure="フォアかバックか分からない"),
    "pitching": Sport("野球の投球", {
        "pitch": Kind("baseball_pitch", "投球", 2.6, 0.8),       # 足を上げる前から。足上げからリリースまで 1.8 秒の人がいた
    }, by_sound=False, gap_s=3.0, which=pitch_of, unsure="選んだほうと反対の腕が速く動いていた"),
}

#: 記録する競技の名前 -> それを見つけるスポーツ
SPORT_OF = {k.domain: name for name, s in SPORTS.items() for k in s.kinds.values()}
