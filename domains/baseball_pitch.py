"""野球の投球。**指標のみ。判定ルールはまだ無い。**

## リリースは、手首が最も速く動いた間の、始めのコマ

球は見ていない。投げる腕の手首が、腰に対して最も速く動いた1コマぶんの間（前のコマ → 次のコマ）を探し、その
**前のコマ**をリリースとする。前は次のコマを返していて、1つ遅かった。実際の1本（24fps）を映像と見比べると、球は
f61 でまだ手にあり、f62 ではもう離れている。手首が最も速いのは、その f61 → f62 の間だった。

ずれは、多くても1コマ。ただし、この間に体は 24fps で 10° 前へ倒れる。60fps なら 4° ほどで済む。

## 撮る向きで、測れるものが違う

単眼の3D復元は奥行きが弱い。位置と傾きは、画面に平行な方向だけを使う（`domains/tennis_stroke.py` と同じ）。

    横から          歩幅、前後の傾き、肘の高さ。足上げ、前の膝
    前か後ろから    横の傾き。足上げ、前の膝

前と後ろからは、まだ実際の映像で確かめていない。

## 出さないもの

- **リリースでの肘の角度と、手の位置。** 手は1コマ（24fps）で 50cm 動き、肘は 74° → 165° → 130° と飛んだ。当てにならない
- **股関節と肩の分離（捻転差）。** 位置だけから出すと、復元の手法を変えただけで 12° 違った
- **最大外旋（MER）。** 上腕の**軸回転**で、関節の位置にほとんど現れない。投球障害の研究が中心に据える量なので、
  この解析だけでは、けがの危険は語れない

## 力の伝わる順序は判定しない

投球の肩の内旋は毎秒約7,000°と言われ、人の動きで最も速い（サーブは 2,500〜3,000°）。体節の時間差もそのぶん短い。
`chain_min_fps` の 240 は、テニスの 60fps と同じ考え方を短い時間差に当てはめた**見積もりで、確かめた値ではない**。
切り出すときに 60fps までに間引くので（`pipeline/strokes.py`）、いまの使い方では判定されない。

AIレポートに渡す根拠表は `domains/baseball_pitch_evidence.py`。
"""

from __future__ import annotations

import numpy as np

from core import Kinematics, joint_angle, smooth
from core.skeleton import L_HIP, L_SHOULDER, L_WRIST, LEGS, NECK, PELVIS, R_HIP, R_SHOULDER, R_WRIST
from domains.base import NotImplementedDomain

#: 投球で連鎖の順序を論じるのに必要と見積もったフレームレート。**未検証**。
PITCH_CHAIN_MIN_FPS = 240.0

#: 接地とみなす水平移動量の、最大移動量に対する比。
#:
#: **接地は「高さ」ではなく「前進が止まること」で決める。**
#:
#: 高さで判定しようとして2回失敗した記録:
#:
#:   1. 「床+3cm」— マウンドは傾斜で、踏み出し足は軸足より**低く**着く。
#:      実測で推定した床を突き抜けて 6〜16cm 下まで行き、接地が 0.3秒遅れて
#:      **接地とリリースが同じフレームに潰れた**
#:   2. 「下降が止まる点」— 足上げから降り始める最初の減速を拾ってしまい、
#:      接地が 1.4秒も早く出た
#:
#: 水平方向にはこの問題が無い。踏み出し足は 1フレーム 15〜18cm で前進し、
#: 着いた瞬間に 0 になる。実際の1球（24fps）では f57 と出て、映像でかかとが着くコマと合った。
FOOT_PLANT_STEP_RATIO = 0.25


def foot_plant(kin: Kinematics, lead: int, pivot: int, lo: int, hi: int) -> int:
    """踏み出し足が着いたフレーム。「前へ出ていた足が止まる」ところを lo〜hi で探す。打撃でも使う。

    lead と pivot は、踏み出し足と軸足の足首。前進は**軸足に対して**測る。体全体の並進のゆらぎに影響されず、
    軸足は着いたままなので、これが本来のストライド。
    """
    if hi - lo < 2:
        return lo
    foot = np.delete(kin.J[:, lead] - kin.J[:, pivot], kin.up_ax, axis=1)       # 水平の2軸
    # 移動量の**大きさ**ではなく、**踏み出す向きの成分**を見る。カメラ空間で出す手法（SAM 3D Body）では
    # 水平2軸の片方が奥行きで、単一画像モデルはそこが最も苦手。大きさを取ると奥行きのジッタが混じり、
    # 止まったあとも動いているように見えた。踏み出しの向きは lo → hi の変位で決める。
    travel = foot[hi] - foot[lo]
    n = float(np.linalg.norm(travel))
    if n > 1e-6:
        along = foot @ (travel / n)
        step = np.diff(along, prepend=along[0])      # 前向きが正
    else:
        step = np.concatenate([[0.0], np.linalg.norm(np.diff(foot, axis=0), axis=-1)])
    # **最大前進のフレームから前向きに**探し、前進が最初に閾値を割った点を接地とする。
    #
    # 「hi から遡って最後に動いていた点」も試したが、打撃で破綻した。
    # 接地後も踏み出し足は小さく動き続ける（かかとの着地、つま先の向き
    # 直し。単一画像モデルではそこにジッタも乗る）ので、遡ると接地が
    # インパクトまでずれ込む。最大前進から前へ辿れば、その後の小さな
    # 動きは閾値の下で無視される。投球の実測（GVHMR f58 / SAM 3D Body f59）
    # はこの方法でも変わらない。
    seg = step[lo:hi + 1]
    peak = int(np.argmax(seg))
    below = np.flatnonzero(seg[peak:] < FOOT_PLANT_STEP_RATIO * seg[peak])
    return min(lo + peak + int(below[0]), hi) if len(below) else hi


class BaseballPitch(NotImplementedDomain):
    name = "baseball_pitch"
    label = "野球 投球（指標のみ）"
    one, unit = "投球", "球"
    chain_min_fps = PITCH_CHAIN_MIN_FPS
    headline = ("stride_pct", "knee_lift_cm", "lean_at_contact_deg", "elbow_line_cm", "lead_knee_min_deg",
                "lean_at_release_deg", "lean_side_deg")
    #: 1球ずつ見るとき（お手本と並べる、AIレポート）だけ足す指標。前回との比較には入れない
    detail_metrics = ("lead_knee_at_release_deg",)
    unreliable_by_view = {
        "side": ("lean_side_deg",),
        "front": ("stride_pct", "lean_at_contact_deg", "elbow_line_cm", "lean_at_release_deg"),
        "behind": ("stride_pct", "lean_at_contact_deg", "elbow_line_cm", "lean_at_release_deg"),
    }
    plot_phases = ("foot_contact", "release")
    views = {"side": "横（胸が見える側）", "front": "前（捕手側）", "behind": "後ろ"}
    target = "捕手側"
    side_key, side_label = "throwing_side", "投げる腕"
    report_phases = ("lift", "foot_contact", "release")
    key_phase = "release"
    #: 並べて見るページで、いちばん低い足から何mの高さまで写すか。軸足は 20cm ほど高いところに立ち、そこで両手を振りかぶる
    headroom_m = 2.5
    #: 腰から見て手足が左右に 2m 以上動くので、3Dも、追いかけずに投げ始めから投げ終わりまでを1つの枠に入れる
    whole_motion = True
    #: マウンドは捕手側へ下がっている。横から見せるとき、床を足の置き場所に合わせて傾ける
    sloping_ground = True
    metric_labels = {
        "stride_pct": ("歩幅", "%", 0, "前足が着いたとき、両足首がどれだけ離れているか。身長に対する割合"),
        "knee_lift_cm": ("足上げの高さ", "cm", 0, "前の膝が、腰よりどれだけ上まで上がったか"),
        "lean_at_contact_deg": ("着地での体の傾き", "°", 0, "前足が着いたとき。捕手側へ倒れると＋"),
        "elbow_line_cm": ("着地での肘の高さ", "cm", 0, "前足が着いたとき。両肩を結んだ線より上なら＋"),
        "lead_knee_min_deg": ("前の膝の曲がり", "°", 0, "着地からリリースまで。小さいほど深い"),
        "lean_at_release_deg": ("リリースでの体の傾き", "°", 0, "捕手側へ倒れると＋"),
        "lean_side_deg": ("リリースでの体の横の傾き", "°", 0, "グラブ側へ倒れると＋"),
        "lead_knee_at_release_deg": ("リリースでの前の膝", "°", 0, "大きいほど伸びている"),
    }
    phase_labels = {"lift": "足上げ", "foot_contact": "前足の着地", "release": "リリース"}
    not_measured = "握り、手首と指の使い方、腕のねじれ、球の速さと回転と行き先、足の向き、回り始める順番やタイミング、肩や肘にかかる力"

    evidence_needed = (
        "横から撮った、ほかの人の投球での確認（いまは1人の1球だけ）。前と後ろからは、まだ1球も無い",
        "60fps で撮った投球での確認。24fps では、リリースの1コマのずれで体の傾きが 10° 変わる",
        f"接地の判定（前進量が最大の {FOOT_PLANT_STEP_RATIO:.0%} を下回った点）。実際の1球では映像と合ったが、割合そのものの根拠は無い",
        "球が手を離れた瞬間を、球を見て決める方法（今は手首が最も速い瞬間で代用している）",
        "最大外旋（MER）を測る手段。上腕の軸回転は関節の位置に出ない",
        "各指標の、良し悪しの境目。本文まで確かめた3本の論文にあるのは、球の速い組と遅い組の平均などで、境目ではない",
    )

    #: 前足の着地からリリースまでの、あり得る範囲 [秒]。投球では 120〜150ms と言われる。大きく外れたら着地を取り違えて
    #: いるので、着地に頼る指標を出さない
    CONTACT_TO_RELEASE_S = (0.08, 0.30)
    #: 横から見て両肩の間が、本当の肩幅のこの割合より狭く写るときは、両肩を結ぶ線の向きが決まらない
    SHOULDERS_SEEN = 0.4

    def side(self, joints: np.ndarray) -> str:
        """投げる腕。手首が最も速く動くほう。"""
        lw = smooth(np.linalg.norm(np.diff(joints[:, L_WRIST], axis=0), axis=-1))
        rw = smooth(np.linalg.norm(np.diff(joints[:, R_WRIST], axis=0), axis=-1))
        return "R" if rw.max() >= lw.max() else "L"

    @staticmethod
    def _legs(kin: Kinematics) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """(踏み出す脚, 軸足の脚)。踏み出すのは、投げる腕の反対側。"""
        left, right = LEGS
        return (left, right) if kin.side == "R" else (right, left)

    def detect_phases(self, kin: Kinematics) -> dict[str, int]:
        """足上げ → 前足の着地 → リリース。"""
        (*_, lead, toe), (*_, pivot, _) = self._legs(kin)
        # 踏み出す足の高さは、軸足に対して見る（体全体の位置のゆらぎを含めない）
        up = kin.height(kin.J[:, [lead, toe]] - kin.J[:, [pivot]]).min(axis=1)
        lift = int(np.argmax(up))
        # リリースは、着地より先に、足上げからあとの全体から探す。着地からあとに限ると、着地の推定が少し遅れただけで
        # 山をまたぎ、着地とリリースが同じコマに潰れる（実測で起きた）
        wrist = kin.J[:, kin.idx("wrist")] - kin.J[:, PELVIS]
        speed = np.linalg.norm(np.diff(wrist, axis=0), axis=-1)                 # speed[i] は、コマ i から i+1 の間の速さ
        fastest = kin.F - 1
        if lift < len(speed):
            # 1コマだけ手が飛ぶことがあるので、ならした速さで場所を決め、その前後2コマでいちばん速い間を採る
            near = lift + int(smooth(speed)[lift:].argmax())
            first = max(lift, near - 2)
            fastest = first + int(speed[first:near + 3].argmax())
        release = int(np.clip(round(kin.known.get("release", fastest)), 0, kin.F - 1))
        return {"lift": lift, "foot_contact": foot_plant(kin, lead, pivot, min(lift, release), release), "release": release}

    @staticmethod
    def on_the_ground(side: str, phases: dict[str, int], run: tuple[int, int, int]) -> bool:
        """映像の上で止まっている足（左0・右1, 始め, 終わりの次）を、床に着いているとみなしてよいか。

        足を上げて構えると、上げた足も止まって見える。投げたあとの軸足も、上げたまま止まる人がいる。
        """
        leg, a, b = run
        middle, lift = (a + b) // 2, phases["lift"]
        if leg == (0 if side == "R" else 1):                    # 踏み出す足
            return not (a <= lift < b or lift <= middle < phases["foot_contact"])
        return middle < phases["release"]

    def _elbow_over_shoulders(self, kin: Kinematics, J: np.ndarray) -> float:
        """両肩を結んだ線から、投げる腕の肘がどれだけ上か [cm]。画面の上で測る。線の向きが決まらなければ NaN。"""
        flat = lambda j: np.array([J[j, 0], kin.height(J[j])])
        across = flat(L_SHOULDER) - flat(R_SHOULDER)
        width = np.linalg.norm(across)
        if width < self.SHOULDERS_SEEN * np.linalg.norm(J[L_SHOULDER] - J[R_SHOULDER]):
            return float("nan")
        up = np.array([-across[1], across[0]]) / width
        up *= np.sign(up @ (flat(NECK) - flat(PELVIS)))
        return float((flat(kin.idx("elbow")) - flat(kin.idx("shoulder"))) @ up * 100)

    def measure(self, kin: Kinematics, phases: dict[str, int]) -> dict:
        nan = float("nan")
        contact, release = phases["foot_contact"], phases["release"]
        lo, hi = self.CONTACT_TO_RELEASE_S
        gap = (release - contact) / kin.fps
        landed = lo <= gap <= hi
        # 画面の横は X 軸（analysis/progress.py の pose_images）。上下が Y 軸でなければカメラの向きが分からないので、横に測るものは出さない
        flat = kin.up_ax == 1
        (hip, knee, lead, _), (*_, pivot, _) = self._legs(kin)
        at_release = kin.at(kin.J, float(np.clip(kin.known.get("release", release), 0, kin.F - 1)))
        stride = kin.J[contact, lead, 0] - kin.J[contact, pivot, 0]
        ahead = np.sign(stride)                                 # 捕手のいる側。画面の右なら 1
        glove = np.sign((at_release[L_HIP, 0] - at_release[R_HIP, 0]) * (1 if kin.side == "R" else -1))

        def lean(J: np.ndarray, toward: float) -> float:
            trunk = J[NECK] - J[PELVIS]
            return float(np.degrees(np.arctan2(trunk[0] * toward, kin.height(trunk))))

        bend = joint_angle(kin.J[:, hip], kin.J[:, knee], kin.J[:, lead])
        return {
            "domain": self.name,
            "throwing_side": kin.side,
            "fps": kin.fps,
            "n_frames": kin.F,
            "phases": phases,
            "stride_pct": float(abs(stride) / kin.stature() * 100) if flat and landed else nan,
            "knee_lift_cm": float((kin.height(kin.J[:, knee] - kin.J[:, PELVIS])[:contact + 1]).max() * 100),
            "lean_at_contact_deg": lean(kin.J[contact], ahead) if flat and landed else nan,
            "elbow_line_cm": self._elbow_over_shoulders(kin, kin.J[contact]) if flat and landed else nan,
            "lead_knee_min_deg": float(bend[contact:release + 1].min()) if landed else nan,
            "lean_at_release_deg": lean(at_release, ahead) if flat else nan,
            "lean_side_deg": lean(at_release, glove) if flat else nan,
            "lead_knee_at_release_deg": float(joint_angle(*at_release[[hip, knee, lead], None])[0]),
            "contact_to_release_s": float(gap),
            "phases_separated": bool(landed),
            "phases_note": "" if landed else (f"前足の着地からリリースまでが {gap * 1000:.0f}ms で、あり得る範囲"
                                              f"（{lo * 1000:.0f}〜{hi * 1000:.0f}ms）の外です。着地を取り違えている疑いがあるので、着地に頼る数字は出しません"),
            "kinetic_chain": kin.kinetic_chain(contact, min(release + 2, kin.F)),
        }


def pitch_of(joints: np.ndarray, hand: str, at: float) -> str | None:
    """投球として記録してよければ、レジストリ上の名前。速く動いたのが、投げる腕と反対の腕なら None。"""
    return BaseballPitch.name if BaseballPitch().side(joints) == ("R" if hand == "right" else "L") else None
