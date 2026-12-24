"""テニス フォアハンドの根拠表。AIレポート（analysis/lesson_coach.py）に渡す唯一の「文献」。

tier と verified の決まりは `domains/golf_swing_evidence.py` と同じ。レポートでの使い分け:

- **tier B**: 練習や「いちばん直したいところ」の裏づけとして、論文へのリンク付きで見せる
- **tier C**: 裏づけには使わない。通説を確かめられたことのように書くのを、止めるために渡す

`claim` は、そのままレポートに載る。1〜2文で、言い切れる範囲だけを書くこと。

## 一次資料（3本とも無料で読める。本文確認 2026-12-25）

[R13] Reid M, Elliott B, Crespo M. Mechanics and Learning Practices Associated with the Tennis Forehand: A Review.
      J Sports Sci Med 2013;12:225-231.
[L10] Landlinger J, Lindinger S, Stöggl T, Wagner H, Müller E. Key Factors and Timing Patterns in the Tennis
      Forehand of Different Skill Levels. J Sports Sci Med 2010;9:643-651.（プロ6人と、年代別の国内ランキング15位以内の若手7人）
[M23] Lambrich J, Muehlbauer T. Front Sports Act Living 2023;5:1165628.（国内ランキングのある女子17人の足裏の圧力）
"""

from __future__ import annotations

from domains.base import TIER_B, TIER_C

VERIFIED = "本文確認"

#: 出典の記号 → レポートに出す短い名前と、開ける場所
PAPERS = {
    "R13": ("Reid ほか 2013", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3761830/"),
    "L10": ("Landlinger ほか 2010", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3761808/"),
    "M23": ("Lambrich・Muehlbauer 2023", "https://doi.org/10.3389/fspor.2023.1165628"),
}

EVIDENCE: list[dict] = [
    {
        "id": "TF-B1", "tier": TIER_B, "verified": VERIFIED,
        "claim": "似た球を打つとき、腕の振り方は1本ごとに変わっても、打点での肘と手首の角度はあまり変わらない。"
                 "大事なのは振り方の細部より、打点での形が毎回そろうこと。",
        "metrics": ["contact_ahead_cm", "contact_height_cm", "elbow_at_contact_deg"],
        "source": "[R13] §The Consistency and Rehearsal (Practice) of Forehand",
        "note": "同じ高さ・同じ方向の球での話。球の高さが違えば打点の高さが違うのは当たり前なので、"
                "高さの幅だけを見て『そろっていない』と言わない。",
    },
    {
        "id": "TF-B2", "tier": TIER_B, "verified": VERIFIED,
        "claim": "うまくなる途中の人のフォアハンドでは、毎回違う球を打つより、同じ球を続けて打つ練習のほうが、"
                 "少なくとも短い期間では効果が高い。慣れてから、球を混ぜた試合に近い練習へ進む。",
        "metrics": ["contact_ahead_cm", "contact_height_cm"],
        "source": "[R13] §The Consistency and Rehearsal (Practice) of Forehand",
        "note": "総説が紹介している研究は、年少者や技術の低い人のもの。上級者では、球を混ぜる練習の効果が報告されている。",
    },
    {
        "id": "TF-B3", "tier": TIER_B, "verified": VERIFIED,
        "claim": "手本になる引き方では、引き終わりに、ベースラインに対して肩が約110°、腰が約90°回っている。",
        "metrics": ["shoulder_turn_deg"],
        "source": "[R13] §Preparatory Trunk Rotation、§Body positions at impact",
        "note": "こちらの『肩の回転』は、引いたところから打点までに回った角度。打点では肩がほぼネットと平行になる"
                "（同じ総説）ので、だいたい同じ意味になる。1台の映像からの推定なので、細かい差は言わない。",
    },
    {
        "id": "TF-B4", "tier": TIER_B, "verified": VERIFIED,
        "claim": "プロと若手の上位選手を比べた研究は、フォアハンドの練習では腰と上体の回転に重点を置くことを勧めている。",
        "metrics": ["shoulder_turn_deg"],
        "source": "[L10] §Practical implications、§Conclusion（[R13] §Trunk Rotations to Impact も同じ向き）",
        "note": "上級者どうしの比較。差が出たのは回転が最も速くなる時刻（約0.02秒の違い）で、この撮影では測れない。"
                "回り始める順番やタイミングの良し悪しは言わない。",
    },
    {
        "id": "TF-B5", "tier": TIER_B, "verified": VERIFIED,
        "claim": "打点での肘の角度は握り方で変わる。イースタンで約130°、それより厚い握りで約100°。",
        "metrics": ["elbow_at_contact_deg"],
        "source": "[R13] §Body positions at impact（Hitting arm and racket angles）",
        "note": "握り方を測っていないので、肘の角度の良し悪しは言わない。",
    },
    {
        "id": "TF-B6", "tier": TIER_B, "verified": VERIFIED,
        "claim": "打ちやすい打点の高さは握り方で変わる。イースタンでは腰より約4cm下、それより厚い握りでは腰より6cm以上うえ。",
        "metrics": ["contact_height_cm"],
        "source": "[R13] §Body positions at impact（Impact location）",
        "note": "ラケットと球が当たる高さの話。こちらは手首の高さを足元から測っているので、そのままは比べられない。",
    },
    {
        "id": "TF-B7", "tier": TIER_B, "verified": VERIFIED,
        "claim": "足の置き方（オープン、スクエアなど）のどれがよいかは決まっていない。"
                 "膝の動きを無理に増やしたり抑えたりすると、ラケットは大きく遅くなった。",
        "metrics": ["knee_min_deg"],
        "source": "[R13] §Lower Limb Positioning and Stance",
        "note": "『もっと膝を曲げて』『この足の置き方で』と、一律に言わない根拠。",
    },
    {
        "id": "TF-B8", "tier": TIER_B, "verified": VERIFIED,
        "claim": "全力で打つと、打つ手の側の足にかかる力が増え、反対の足にかかる力は減った。",
        "metrics": [],
        "source": "[M23] Abstract、§Results",
        "note": "『前足に体重を乗せて打つのが正解』と、一律に言わない根拠。こちらは足にかかる力を測っていない。",
    },
    {
        "id": "TF-B9", "tier": TIER_B, "verified": VERIFIED,
        "claim": "振り抜きは大切とされるが、ほとんど調べられていない。",
        "metrics": ["wrap_cm"],
        "source": "[R13] §Follow-Through",
        "note": "振り抜きの数字だけで、良し悪しを言わない。どう振り抜いたかを述べるのはよい。",
    },
    {
        "id": "TF-C1", "tier": TIER_C, "verified": VERIFIED,
        "claim": "球のところまで動く動作は、ほとんど調べられていない。足さばきの練習は、コーチの経験に頼っている。",
        "metrics": [],
        "source": "[R13] §Player Court Movement to Intercept the Ball and Stroke Recovery",
        "note": "足さばきの練習を勧めるのはよい。研究の裏づけがあるとは書かない。",
    },
    {
        "id": "TF-C2", "tier": TIER_C, "verified": VERIFIED,
        "claim": "いつも同じところで打つには、足・体・ラケットを間に合うように合わせる必要がある、と総説の著者は考えている。",
        "metrics": ["contact_ahead_cm", "contact_height_cm"],
        "source": "[R13] §Body positions at impact（Impact location）",
        "note": "著者の推論で、測った結果ではない。理由の説明に使ってよいが、証明されたことのように書かない。",
    },
    {
        "id": "TF-C3", "tier": TIER_C, "verified": VERIFIED,
        "claim": "引くときに反対の手をラケットに添える、という指導は広く行われているが、確かめた3本の論文に、効果を調べた話は無い。",
        "metrics": ["both_hands_pct"],
        "source": "なし",
        "note": "できていれば、良いところとして書いてよい。研究の裏づけがあるとは書かない。",
    },
    {
        "id": "TF-C4", "tier": TIER_C, "verified": VERIFIED,
        "claim": "打点で頭を動かさない一流選手が多い、という観察はあるが、測ったデータは乏しい。",
        "metrics": [],
        "source": "[R13] §Body positions at impact（Stability of the head）",
        "note": "この計測では頭の動きを見ていない。",
    },
]
