"""野球 投球の根拠表。AIレポート（analysis/lesson_coach.py）に渡す唯一の「文献」。

tier と verified の決まり、レポートでの使い分けは `domains/tennis_forehand_evidence.py` と同じ。

論文の膝の角度は、まっすぐを 0° とした「曲げた角度」。こちらの関節の角度は、まっすぐが 180°。
ここには、180 から引いて、こちらの角度に直した値を書く。

## 一次資料（3本とも無料で読める。本文確認 2026-12-25）

[K14] Kageyama M, Sugiyama T, Takai Y, Kanehisa H, Maeda A. Kinematic and Kinetic Profiles of Trunk and Lower Limbs
      during Baseball Pitching in Collegiate Pitchers. J Sports Sci Med 2014;13:742-750.
      （大学生の投手30人のうち、球の速い10人と遅い10人を比べている。マウンドから全力の速球10球）
[V18] van Trigt B, Schallig W, van der Graaff E, Hoozemans MJM, Veeger D. Knee Angle and Stride Length in Association
      with Ball Speed in Youth Baseball Pitchers. Sports 2018;6:51.
      （10〜18歳の、代表や育成組織の投手52人。1人5球。人どうしの比較）
[R25] Ramsey DK, Crotin RL. Influence of Stride Length on Pelvic-Trunk Separation and Proximal Plyometrics in Baseball
      Pitching. Life 2025;15:1440.
      （高校生と大学生の投手19人。同じ人に、歩幅を広くした試合と狭くした試合を投げてもらった。平らな床から、
      5.7m先の網へ。表の数字は確かめていないので、本文に書いてあることだけを使う）

読めなかったもの: 総説 Diffendaffer ほか 2023（Sports Health 15:274）は、要約しか確かめられなかったので使わない。
"""

from __future__ import annotations

from domains.base import TIER_B, TIER_C

VERIFIED = "本文確認"

#: 出典の記号 → レポートに出す短い名前と、開ける場所
PAPERS = {
    "K14": ("Kageyama ほか 2014", "https://jssm.org/jssm-13-742.xml-Fulltext"),
    "V18": ("van Trigt ほか 2018", "https://doi.org/10.3390/sports6020051"),
    "R25": ("Ramsey・Crotin 2025", "https://doi.org/10.3390/life15091440"),
}

EVIDENCE: list[dict] = [
    {
        "id": "BP-B1", "tier": TIER_B, "verified": VERIFIED,
        "claim": "大学生の投手で、球の速い組と遅い組を比べると、速い組のほうが、リリースで前の膝が伸びていた"
                 "（平均で約152°と約138°。まっすぐが180°）。着地からリリースにかけて伸ばす動きも速かった。",
        "metrics": ["lead_knee_at_release_deg", "lead_knee_min_deg"],
        "source": "[K14] §Results（Table 2）、§Discussion",
        "note": "別々の人どうしの比較で、膝の使い方を変えて試した結果ではない。『伸ばせば速くなる』と言い切らない。"
                "数字は10人の平均で、目標でも正解でもない。伸ばす速さは測っていない。",
    },
    {
        "id": "BP-B2", "tier": TIER_B, "verified": VERIFIED,
        "claim": "10〜18歳の投手52人でも、リリースで前の膝が伸びている人ほど、球が速い傾向があった。"
                 "ただし差は小さく、膝が20°ほど伸びていて、時速1.6kmほど。",
        "metrics": ["lead_knee_at_release_deg"],
        "source": "[V18] §3 Results、§4 Discussion",
        "note": "関係があるというだけで、原因とは示されていない。伸ばしきると膝を痛めることがあるとも書かれているので、"
                "『まっすぐ伸ばしきる』ように言わない。",
    },
    {
        "id": "BP-B3", "tier": TIER_B, "verified": VERIFIED,
        "claim": "歩幅が広い人ほど球が速い、とは言えなかった。10〜18歳の投手52人で関係が見つからず、"
                 "大学生でも、球の速い組と遅い組の歩幅は、どちらも身長の約85%だった。",
        "metrics": ["stride_pct"],
        "source": "[V18] §3 Results、[K14] §Results（Table 2）",
        "note": "『歩幅を広げれば速くなる』と書かない。約85%は大学生の平均で、目標ではない。こちらの歩幅は、"
                "身長も映像からの推定なので、数%の違いは言わない。",
    },
    {
        "id": "BP-B4", "tier": TIER_B, "verified": VERIFIED,
        "claim": "同じ投手に、歩幅を広くしたときと狭くしたときで投げてもらった実験では、球の速さは変わらず、"
                 "腰と上体が回るタイミングが変わった。",
        "metrics": ["stride_pct"],
        "source": "[R25] §Results、§Discussion",
        "note": "平らな床から近くの網へ投げた実験で、マウンドではない。回るタイミングは、こちらでは測っていないので、"
                "この人のタイミングの良し悪しは言わない。",
    },
    {
        "id": "BP-B5", "tier": TIER_B, "verified": VERIFIED,
        "claim": "大学生の投手では、球の速い組のほうが、リリースで体が捕手側へ深く倒れていた（平均で約28°と約19°）。",
        "metrics": ["lean_at_release_deg"],
        "source": "[K14] §Results（Table 3）、§Discussion",
        "note": "別々の人どうしの比較。どこまで倒すのがよいかは示されていないので、大きいほど良いとは書かない。"
                "リリースの見つけ方が1コマずれるだけで、24fps なら約10°、60fps でも約4°動く。小さな違いは言わない。",
    },
    {
        "id": "BP-B6", "tier": TIER_B, "verified": VERIFIED,
        "claim": "前足が着いた瞬間、大学生の投手の体は、ほぼまっすぐか、わずかに後ろへ傾いている（平均で −3〜−4°）。"
                 "球の速い組と遅い組で、差は見つからなかった。",
        "metrics": ["lean_at_contact_deg"],
        "source": "[K14] §Results（Table 3）",
        "note": "後ろへ傾いているのを、欠点と呼ばない。カメラが傾いていると、そのぶんずれる。",
    },
    {
        "id": "BP-B7", "tier": TIER_B, "verified": VERIFIED,
        "claim": "前足が着いた瞬間の膝の曲がり具合と、球の速さには、関係が見つかっていない"
                 "（平均は、大学生で約135°、10〜18歳で約140°。まっすぐが180°）。",
        "metrics": ["lead_knee_min_deg"],
        "source": "[V18] §3 Results、[K14] §Results（Table 2）",
        "note": "こちらの『前の膝の曲がり』は、着地からリリースまでの、いちばん深いところの値。着地の瞬間より小さく出るので、"
                "この平均とそのまま比べない。",
    },
    {
        "id": "BP-C1", "tier": TIER_C, "verified": VERIFIED,
        "claim": "足上げの高さ、着地での肘の高さ、リリースでの体の横の傾きが、どれくらいあればよいかは、"
                 "確かめた3本の論文には無い。",
        "metrics": ["knee_lift_cm", "elbow_line_cm", "lean_side_deg"],
        "source": "なし",
        "note": "数字を述べるのと、1球ごとの違いや前回との違いを述べるのはよい。高い・低い、足りない、とは言わない。",
    },
    {
        "id": "BP-C2", "tier": TIER_C, "verified": VERIFIED,
        "claim": "どの数字が、肩や肘のけがにつながるかは、確かめた3本の論文では測っていない。",
        "metrics": [],
        "source": "なし",
        "note": "『肩や肘を痛める』『けがの予防になる』と書かない。",
    },
    {
        "id": "BP-C3", "tier": TIER_C, "verified": VERIFIED,
        "claim": "どんな練習をすれば、フォームが変わったり球が速くなったりするかは、確かめた3本の論文では試していない。",
        "metrics": [],
        "source": "なし",
        "note": "練習を勧めるのはよい。研究の裏づけがあるとは書かない。肩と肘は使いすぎで痛めやすいので、全力で投げる球を"
                "増やす練習は勧めず、球を投げない動きの練習を先に置く。投げる数は、コーチが決める。",
    },
]
