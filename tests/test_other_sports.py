"""サーブ以外の競技: どの競技も同じ形で動くこと、局面を取り違えないこと（レビューで見つかった不具合の再発防止）。"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import analysis
import domains
from domains import base
from tests.synth import synth_batting, synth_golf, synth_pitch, synth_serve, synth_standing


# --------------------------------------------------------------------------
# どの競技にも共通の約束（issue 011）
# --------------------------------------------------------------------------
def test_every_domain_measures_without_crashing():
    """合成サーブを全ドメインに通す。局面検出が例外を投げないこと。

    動作としては正しくない（サーブをゴルフとして測る）が、**どのドメインも
    同じ (F,24,3) を受けて JSON 化できる辞書を返す**という契約を守らせる。
    """
    joints, _ = synth_serve(fps=120.0)
    for name in domains.names():
        d, kin = analysis.kinematics_for(joints, 120.0, name)
        m = d.measure(kin, d.detect_phases(kin))
        json.dumps(m)                      # numpy が残っていれば例外
        assert m["n_frames"] == joints.shape[0]
        assert d.report(m, d.judge(m)), f"{name} のレポートが空"


def test_unimplemented_domains_make_no_threshold_claims():
    """閾値の出典が無いドメインは、独自の判定を出してはいけない。

    テニスでは、出典を確認していない数値で**プロの技術を欠点と判定していた**。
    新しい競技で同じことを繰り返さないための歯止め。

    tier の文字列だけを見ても意味がない（判定を書いた本人が "A" と
    名乗れてしまう）。**id で縛る。** 未実装ドメインが出してよいのは
    `domains/base.py` が全競技共通で持つ連鎖の判定ただ1つで、
    それ以外の id が出てきたら、そのドメインに独自ルールが足された証拠。
    """
    joints, _ = synth_serve(fps=120.0)
    for name in domains.names():
        if name == "tennis_serve":
            continue
        d, kin = analysis.kinematics_for(joints, 120.0, name)
        m = d.measure(kin, d.detect_phases(kin))
        found = d.judge(m)
        assert {f["id"] for f in found} <= {"kinetic_chain_order"}, \
            f"{name} が base.py 以外の判定を出している: {[f['id'] for f in found]}"
        assert {f["tier"] for f in found} <= {"A"}, f"{name} に非TIER Aの判定がある"
        assert type(d).judge is base.NotImplementedDomain.judge, \
            f"{name} が judge を上書きしている。出典を確認したなら tier と共に記録すること"
        assert d.evidence_needed, f"{name} に evidence_needed が無い"


def test_unknown_domain_is_rejected_with_the_list():
    with pytest.raises(KeyError, match="使えるのは"):
        domains.get("tennis_smash")


# --------------------------------------------------------------------------
# ゴルフ
# --------------------------------------------------------------------------
def test_golf_top_is_not_the_finish():
    """フィニッシュで手が最も高く上がっても、トップを取り違えないこと。

    クリップ全体の argmax で「トップ」を決めていたため、フィニッシュを拾って
    トップ＝インパクト＝フィニッシュが同じフレームに潰れ、リード側の判定まで
    裏返っていた（フィニッシュでは伸びている腕が左右逆になるため）。
    """
    m, _ = analysis.analyze(synth_golf(finish_high=True), 60.0, "golf_swing")
    ph = m["phases"]
    assert ph["top"] < ph["impact"] < ph["finish"]
    assert m["lead_side"] == "L", "右打ちのリード側は左。フィニッシュを拾うと右になる"


def test_golf_tempo_ignores_idle_footage():
    """構えている時間が長くてもテンポが変わらないこと。

    バックスイングをフレーム0から測っていたため、前に立っているだけの映像が
    そのまま tempo_ratio に乗っていた（4秒足すと 2.3 → 15.7）。
    """
    ratios = [analysis.analyze(synth_golf(idle=k), 60.0, "golf_swing")[0]["tempo_ratio"]
              for k in (0, 60, 240)]
    assert max(ratios) - min(ratios) < 0.01, f"待機時間でテンポが動く: {ratios}"


def test_golf_tempo_is_nan_when_the_swing_is_cut_off():
    """スイングが入っていないクリップで、それらしい数字を出さないこと。"""
    m, _ = analysis.analyze(synth_golf()[:32], 60.0, "golf_swing")
    assert math.isnan(m["tempo_ratio"])


def test_golf_takeaway_survives_pause_at_top():
    """トップで手が止まっても、テイクバックはトップ自身に潰れない。

    GEM-X の DDIM 出力で、切り返しの一瞬の停止が「トップまでで最後に遅かった
    枚」になり、テイクバックが frame 0 に飛んだ。遡る起点をバックスイングの
    速さの頂点にすれば、構えの終わり（f80）が返る。
    """
    from domains.golf_swing import GolfSwing
    speed = np.concatenate([
        np.full(80, 0.1),                 # 構え（揺れ）
        np.linspace(0.8, 1.2, 20),        # バックスイング f80〜99（動き出しは閾値超え）
        np.linspace(1.2, 0.05, 11),       # トップへ減速、f110 で止まる
        np.linspace(0.05, 6.0, 8),        # ダウンスイング
        np.linspace(6.0, 0.3, 30),
    ])
    top = 110
    assert speed[top] < 0.1 * speed.max()          # 前提: トップは「遅い」
    assert GolfSwing._takeaway(speed, top) == 80


# --------------------------------------------------------------------------
# 野球
# --------------------------------------------------------------------------
def test_pitch_contact_uses_forward_travel_not_height():
    """接地を**前進が止まる点**で取ること。マウンドの傾斜があっても動く。

    高さで判定していたときは、踏み出し足が推定した床を突き抜けるため
    接地が 0.3〜1.4秒ずれ、接地とリリースが同じフレームに潰れた。
    """
    J, lift, contact, release, fps = synth_pitch()
    m, _ = analysis.analyze(J, fps, "baseball_pitch")
    ph = m["phases"]
    assert abs(ph["foot_contact"] - contact) <= 2, \
        f"接地 {ph['foot_contact']} が正解 {contact} から離れすぎ"
    assert ph["foot_contact"] < ph["release"], "接地とリリースが潰れている"
    assert m["phases_separated"], f"{m['contact_to_release_s']*1000:.0f}ms"


def test_pitch_contact_survives_a_steeper_mound():
    """傾斜を倍にしても接地の検出が動くこと（高さ基準なら必ず壊れる）。"""
    for drop in (0.0, 0.20, 0.40):
        J, lift, contact, release, fps = synth_pitch(mound_drop=drop)
        m, _ = analysis.analyze(J, fps, "baseball_pitch")
        assert abs(m["phases"]["foot_contact"] - contact) <= 2, f"傾斜 {drop}m で失敗"


def test_pitch_refuses_when_contact_and_release_are_implausible():
    """接地→リリースが力学的な範囲を外れたら、依存する指標を出さないこと。"""
    J, lift, contact, release, fps = synth_pitch()
    # リリースを不自然に遅らせ、接地との間隔を広げる
    m, _ = analysis.analyze(J[:contact + 40] if len(J) > contact + 40 else J, fps,
                            "baseball_pitch")
    bad = analysis.analyze(np.repeat(J[:1], 8, axis=0), fps, "baseball_pitch")[0]
    assert not bad["phases_separated"]
    assert np.isnan(bad["stride_ratio"])
    assert np.isnan(bad["hip_shoulder_separation_deg"])


def test_swing_lead_side_is_the_striding_foot():
    J, *_ = synth_batting()
    assert domains.get("baseball_swing").side(J) == "L"


def test_swing_finds_plant_and_contact():
    """接地＝前進が止まる点、インパクト＝手の最速。両方が正解の近くに来ること。"""
    J, lift, plant, contact, fps = synth_batting()
    m, _ = analysis.analyze(J, fps, "baseball_swing")
    ph = m["phases"]
    assert abs(ph["contact"] - contact) <= 1, ph
    assert abs(ph["foot_plant"] - plant) <= 2, ph
    assert ph["lift"] < ph["foot_plant"] < ph["contact"], ph
    assert m["phases_separated"], m["phases_note"]
    assert abs(m["stride_m"] - 0.30) < 0.06


# --------------------------------------------------------------------------
# オペラ
# --------------------------------------------------------------------------
def test_opera_sway_measures_displacement_not_radius():
    """円を描く揺れが「揺れていない」と出ないこと。

    平均位置からの距離の**標準偏差**を取っていたため、半径が一定の動き
    （＝円）では 0 になっていた。半径10cmで回っても 0.03cm と出ていた。
    足元は固定し、上体だけを動かす（重心は足元基準で測る）。
    """
    t = np.linspace(0, 4 * np.pi, 240)
    r = 0.10
    circle = np.stack([r * np.cos(t), np.zeros_like(t), r * np.sin(t)], 1)
    line = np.stack([r * np.sin(t), np.zeros_like(t), np.zeros_like(t)], 1)

    m_c, _ = analysis.analyze(synth_standing(circle), 60.0, "opera_posture")
    m_l, _ = analysis.analyze(synth_standing(line), 60.0, "opera_posture")
    m_s, _ = analysis.analyze(synth_standing(np.zeros((240, 3))), 60.0, "opera_posture")

    # 足は動かさないので重心は振幅の 97% ほど動く（足の質量ぶん小さい）
    assert 9.0 < m_c["com_sway_cm"] < 10.0          # 円: ほぼ半径
    assert 6.4 < m_l["com_sway_cm"] < 7.1           # 直線: ほぼ振幅の 1/√2
    assert m_s["com_sway_cm"] < 0.01                # 静止


def test_opera_shoulder_tilt_does_not_saturate():
    """肩の傾きが 45° で頭打ちにならないこと。

    arctan2 の隣辺に肩間の3D距離（＝斜辺）を入れていたため、真の90°でも
    45°と出ていた。
    """
    for want in (0, 20, 45, 60, 90):
        m, _ = analysis.analyze(synth_standing(np.zeros((30, 3)), tilt_deg=want),
                                60.0, "opera_posture")
        assert abs(m["shoulder_tilt_mean_deg"] - want) < 0.5, \
            f"{want}° が {m['shoulder_tilt_mean_deg']:.1f}° と出た"
