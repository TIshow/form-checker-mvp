"""根拠表の決まり: 出典の書き方と、指標の名前。AIレポートは、この表だけを裏づけに使う。"""

from __future__ import annotations

import pytest

import domains
from core.audio import SUMMARY_LABELS
from domains import base
from domains.opera_posture import OperaPosture


@pytest.mark.parametrize("name", ["golf_swing", "tennis_forehand", "tennis_serve", "baseball_pitch"])
def test_evidence_entries_are_well_formed(name):
    evidence, papers = domains.evidence(name)
    known, ids = set(domains.get(name).metric_labels), set()
    if name == "golf_swing":
        known |= {"kinetic_chain", "downswing_s", "backswing_s", "x_factor_max_deg", "lead_knee_at_top_deg",
                  "spine_tilt_address_deg", "grip_spread_mean_cm"}
    for e in evidence:
        assert e["id"] not in ids, f"id 重複 {e['id']}"; ids.add(e["id"])
        assert e["tier"] in (base.TIER_A, base.TIER_B, base.TIER_C)
        assert e["verified"] in ("本文確認", "未確認")
        assert e["claim"] and e["source"]
        for m in e["metrics"]:
            assert m in known, f"{e['id']} が未知の指標 {m} を指している"
        if e["tier"] in (base.TIER_A, base.TIER_B):
            assert e["verified"] == "本文確認", f"{e['id']}: tier {e['tier']} は本文確認が要る"
            assert "§" in e["source"] or "Abstract" in e["source"], f"{e['id']}: セクション番号まで書くこと"
            assert not papers or e["source"][1:].split("]")[0] in papers, f"{e['id']}: 出典の記号が PAPERS に無い"


def test_opera_evidence_entries_are_well_formed():
    known = set(OperaPosture.metric_labels) | {f"audio_{k}" for k in SUMMARY_LABELS}
    for e in domains.evidence("opera_posture")[0]:
        assert e["tier"] in (base.TIER_A, base.TIER_B, base.TIER_C)
        assert e["verified"] in ("本文確認", "未確認")
        for m in e["metrics"]:
            assert m in known, f"{e['id']} が未知の指標 {m} を指している"
        if e["tier"] == base.TIER_B:
            assert e["verified"] == "本文確認"
