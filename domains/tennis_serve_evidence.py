"""テニス サーブの根拠表。AIレポート（analysis/lesson_coach.py）に渡す唯一の「文献」。

tier と verified の決まり、レポートでの使い分けは `domains/tennis_forehand_evidence.py` と同じ。

論文の膝と肘の角度は、まっすぐを 0° とした「曲げた角度」。こちらの関節の角度は、まっすぐが 180°。
ここには、180 から引いて、こちらの角度に直した値を書く。

## 一次資料（2本とも無料で読める。本文確認 2026-12-25）

[J24] Jacquier-Bret J, Gorce P. Kinematics characteristics of key point of interest during tennis serve among tennis
      players: a systematic review and meta-analysis. Front Sports Act Living 2024;6:1432030.
      （27件の研究のまとめ。子どもから大人、学生からプロまでが混ざっている）
[H21] Hornestam JF, Souza TR, Magalhães FA, Begon M, Santos TRT, Fonseca ST. The Effects of Knee Flexion on Tennis Serve
      Performance of Intermediate Level Tennis Players. Sensors 2021;21:5254.
      （試合に出ている13〜17歳の中級者32人。1人5本の平均で比べている）
"""

from __future__ import annotations

from domains.base import TIER_B, TIER_C

VERIFIED = "本文確認"

#: 出典の記号 → レポートに出す短い名前と、開ける場所
PAPERS = {
    "J24": ("Jacquier-Bret・Gorce 2024", "https://doi.org/10.3389/fspor.2024.1432030"),
    "H21": ("Hornestam ほか 2021", "https://doi.org/10.3390/s21165254"),
}

EVIDENCE: list[dict] = [
    {
        "id": "TS-B1", "tier": TIER_B, "verified": VERIFIED,
        "claim": "中級の若手32人を、構えで前の膝を深く曲げる組と浅い組に分けて比べると、"
                 "深い組のほうが、打つ直前のラケットが速かった。",
        "metrics": ["min_knee_deg_overall"],
        "source": "[H21] §3.2 Tennis Serve Performance、§5 Conclusions",
        "note": "もともとの打ち方で人を分けた比較で、曲げ方を変えて試した結果ではない。『深く曲げれば速くなる』と言い切らない。"
                "打点の高さには差が無かったので、膝を深くすれば打点が高くなる、とも書かない。",
    },
    {
        "id": "TS-B2", "tier": TIER_B, "verified": VERIFIED,
        "claim": "球を上げて構えたとき（トロフィーの形）の前の膝の角度は、平均で約115°（まっすぐが180°）。",
        "metrics": ["min_knee_deg_overall"],
        "source": "[J24] §3.4、§4.4（前の膝を64.5°曲げている）",
        "note": "平均は、目標でも正解でもない。こちらの膝角は、左右のうち深く曲がったほうの、いちばん深いところの値なので、"
                "論文の測り方より少し小さく出やすい。",
    },
    {
        "id": "TS-B3", "tier": TIER_B, "verified": VERIFIED,
        "claim": "打点で肘は伸びきっていない。平均で約150°（まっすぐが180°）で、選手によっても研究によっても大きく違う。",
        "metrics": ["elbow_at_contact_deg"],
        "source": "[J24] §3.6（肘を30.1°曲げている）",
        "note": "150°くらいの肘を、欠点のように書かない。もっと伸ばすように、とも言わない。",
    },
    {
        "id": "TS-B4", "tier": TIER_B, "verified": VERIFIED,
        "claim": "ラケットの速さの4〜5割は、腕を内側へ回す動きから生まれると報告されている。",
        "metrics": ["racket_drop_deg"],
        "source": "[J24] §4.4",
        "note": "腕を回す動きそのものは、測っていない。こちらのラケットドロップは、手の向きから見た、ラケットの下がり具合の目安。"
                "どれくらいがよいかの基準は無いので、深い・浅いを良し悪しで言わない。",
    },
    {
        "id": "TS-C1", "tier": TIER_C, "verified": VERIFIED,
        "claim": "打点の高さや、重心が上がる量が、どれくらいあればよいかは、確かめた2本の論文には無い。",
        "metrics": ["contact_height_m", "com_rise_m"],
        "source": "なし",
        "note": "数字を述べるのと、1本ごとの違いや前回との違いを述べるのはよい。足りない、とは言わない。",
    },
    {
        "id": "TS-C2", "tier": TIER_C, "verified": VERIFIED,
        "claim": "どんな練習をすればサーブがうまくなるかは、確かめた2本の論文では調べていない。",
        "metrics": [],
        "source": "なし",
        "note": "練習を勧めるのはよい。研究の裏づけがあるとは書かない。",
    },
    {
        "id": "TS-C3", "tier": TIER_C, "verified": VERIFIED,
        "claim": "膝の曲げ方と、けがや関節にかかる力との関係は、中級者を調べた論文でも測っていない。",
        "metrics": ["min_knee_deg_overall"],
        "source": "[H21] §2.1、§4 Discussion",
        "note": "『肩や肘を痛める』と書かない。",
    },
]
