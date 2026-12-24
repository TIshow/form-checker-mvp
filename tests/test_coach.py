"""生成AI コーチ（ゴルフ・オペラ）: 根拠表の規律と、根拠 id の機械照合。"""

from __future__ import annotations

import pytest

import analysis
import domains
from analysis import coach
from core.audio import SUMMARY_LABELS
from domains import base
from domains.opera_posture import OperaPosture
from tests.synth import synth_serve


@pytest.mark.parametrize("name", ["golf_swing", "tennis_forehand"])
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


def test_coach_validate_keeps_only_verified_tier_ab_with_matching_metric():
    ev = domains.evidence("golf_swing")[0]
    raw = {"improvements": [
        {"title": "ok", "metric": "downswing_s", "observed": "0.3", "evidence_id": "G-B1", "why": "", "advice": "", "confidence": "low"},
        {"title": "tier C", "metric": "head_move_cm", "observed": "7", "evidence_id": "G-C2", "why": "", "advice": "", "confidence": "high"},
        {"title": "未確認", "metric": "spine_tilt_change_deg", "observed": "1", "evidence_id": "G-C4", "why": "", "advice": "", "confidence": "high"},
        {"title": "指標不一致", "metric": "head_move_cm", "observed": "7", "evidence_id": "G-B1", "why": "", "advice": "", "confidence": "high"},
        {"title": "捏造 id", "metric": "tempo_ratio", "observed": "2.8", "evidence_id": "G-Z9", "why": "", "advice": "", "confidence": "high"},
    ], "observations": [], "not_measured": [], "caveats": []}
    out = coach.validate(raw, ev)
    assert [i["title"] for i in out["improvements"]] == ["ok"]
    assert out["demoted"] == 4 and len(out["observations"]) == 4


def test_coach_run_with_fake_client_produces_saved_shape():
    J, _ = synth_serve(fps=30)
    m = analysis.analyze_json(J, 30, "golf_swing")["metrics"]
    inp = coach.CoachInput("synthetic", "golf_swing", m, domains.evidence("golf_swing")[0], "合成データ")
    prompt = coach.build_prompt(inp)
    assert "G-A1" in prompt and "tempo_ratio" in prompt and "根拠表" in prompt

    class _Msg:  # anthropic の返り値の形だけ真似る
        stop_reason, model = "end_turn", "fake"
        content = [type("B", (), {"type": "text", "text": '前置き {"improvements": [{"title":"t","metric":"downswing_s",'
                                          '"observed":"x","evidence_id":"G-B1","why":"w","advice":"a","confidence":"low"}],'
                                          '"observations": [], "not_measured": ["側屈"], "caveats": ["30fps"]} 後置き'})()]

    class _Client:
        class beta:
            class messages:
                @staticmethod
                def create(**kw):
                    assert kw["system"] == coach.SYSTEM
                    return _Msg()

    out = coach.run(inp, client=_Client(), model="fake")
    assert out["improvements"][0]["evidence_id"] == "G-B1"
    assert out["not_measured"] == ["側屈"]
    assert out["generated_by"] == "fake" and out["clip"] == "synthetic"
