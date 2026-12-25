"""テニスのストローク（フォアハンド・バックハンド）。**指標のみ。判定ルールはまだ無い。**

ラリーから切り出した1本（`tools/find_strokes.py`）を測る。

## 打点は音から受け取る

手が最も速い瞬間は、打点と数枚ずれる。手は毎秒8mほどで動くので、2枚（60fps）ずれると
打点の位置が25cm以上変わる。だから打点の時刻は打球音で決め、`kin.known["contact"]` で受け取る。
音で決めた時刻はコマの境目に揃わないので、打点の姿勢は前後のコマから補間する。
音が無いときだけ、手の最速で代用する。

## 体を基準に測る

SAM 3D Body は体全体の位置が10cmほど揺れる（issue 021）。腰や足を基準にすれば打ち消せるので、
床や画面に対する位置は使わない。

## 撮る向きで、測れるものが違う

単眼の3D復元は奥行きが弱い。画面に平行な方向だけを位置の指標に使う。

    横から      打点が体のどれだけ**前**か、高さ、肘。膝、肩の回転、前後の傾き
    前から      打点が体からどれだけ**横に離れて**いるか、高さ、肘。膝、肩の回転、左右の傾き
    後ろから    膝、肩の回転、左右の傾きだけ

後ろからでは、打点で手が体の前に隠れる。見えない手の位置は復元が推測で埋めるので、実際のフォア8本の
うち3本で手首が20〜30cm外れた。公式の設定を4通り試しても同じだった。横や前から撮っても手が体の
向こうに隠れることはある（たとえば右利きのフォアを左から撮ったとき）ので、隠れた打球では打点の
数字を出さない（`_hand_hidden`）。

ネットの向きは入力しなくてよい。横から撮ったときは、引いてから打つまでに手が進む側がネット側になる。

## フォアとバックの見分け

振る向きで決める。上から見て、右利きのフォアは反時計回り、バックは時計回り（左利きは逆）。
フォアの記録にバックが混ざると利き手が逆に出るので、比較の前に必ず気付ける（`side_key`）。

ただし、手が頭よりずっと上にある打球は、サーブとして分ける（`stroke_of`。測るのは `tennis_serve.py`）。
"""

from __future__ import annotations

import numpy as np

from core import Kinematics, detect_up_axis, joint_angle
from core.skeleton import (
    FOOT_IDS, HEAD, L_ANKLE, L_ELBOW, L_FOOT, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NECK, PELVIS,
    R_ANKLE, R_ELBOW, R_FOOT, R_HIP, R_KNEE, R_SHOULDER, R_WRIST, SIDED,
)
from domains.base import NotImplementedDomain

ARMS = [L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]
#: 引いたところを、打点の何秒前まで探すか
LOOK_BACK_S = 1.0
#: 引いたところ = 肩のひねりが、最大のこの割合を最後に保っていたコマ（戻り始める直前）。
#: 手の位置で決めると、体だけ先に回る人で打点の直前になる。実際の14本で、手では打点の
#: 0.10〜0.87秒前とばらつき、肩では 0.13〜0.27秒前に揃った
STILL_TURNED = 0.9
#: 低いほうの足との高さの差がこれ以内なら、着いている脚とみなす [m]
ON_GROUND_M = 0.05
#: 肩と腰を結んだ四角より、体はこれだけ外まである [m]。この内側に写る手は体に隠れている
BODY_MARGIN_M = 0.05
#: 振り抜きと振り終わりを、打点の何秒後まで見るか。切り出したクリップは、打点の 0.6 秒後で終わる
WRAP_S = 0.55
#: 打点の前後で、打つ手が頭よりこれ以上高ければ、サーブとみなす [m]。実際のサーブ44本では 47cm 以上、フォア6本では
#: 頭より 33cm 以上低かった
OVERHEAD_M = 0.2
#: 両手首の間がこれ以内なら、反対の手をラケットに添えているとみなす [m]。持ち手から首までは 35cm ほど。
#: 実際の7本では、添えている間は 22〜36cm、離すとすぐ 50cm を超えた
BOTH_HANDS_M = 0.45


def swing_turn(joints: np.ndarray) -> float:
    """振った向き。上から見て反時計回りが正、時計回りが負。絶対値は確かさ（0〜1）。

    速く動いたところほど重く数えるので、ゆっくり引いて戻す動きには引っ張られない。
    """
    up_ax, up_sign = detect_up_axis(joints)
    r = joints[:, ARMS] - joints[:, [PELVIS]]
    v = np.gradient(r, axis=0)
    spin = np.cross(r, v)[..., up_ax] * up_sign * np.linalg.norm(v, axis=-1)
    return float(spin.sum() / (np.abs(spin).sum() + 1e-12))


def stroke_of(joints: np.ndarray, hand: str, contact: float) -> str | None:
    """フォアか、バックか、サーブか。レジストリ上の名前で返す。はっきりしなければ None。contact は打点のコマ。

    フォアとバックは、実際の14本で向きがすべて正しく、絶対値は 0.25〜0.72 だった。
    スマッシュはサーブになる。体の使い方が違うので、外すのは選ぶ人に任せる。
    """
    up_ax, up_sign = detect_up_axis(joints)
    near = joints[max(0, round(contact) - 3):round(contact) + 4, :, up_ax] * up_sign
    if (near[:, R_WRIST if hand == "right" else L_WRIST] - near[:, HEAD]).max() > OVERHEAD_M:
        return "tennis_serve"
    turn = swing_turn(joints)
    if abs(turn) < 0.15:
        return None
    return "tennis_forehand" if (turn > 0) == (hand == "right") else "tennis_backhand"


class Tennis:
    """サーブとストロークに共通の、揃える局面と呼び名。"""
    key_phase = "contact"
    one, unit, target = "打球", "本", "ネット側"
    side_key, side_label = "racket_side", "打つ手"
    not_measured = "握り、ラケットの面、球の高さと速さ、トスの位置、打った球が入ったか、足の向き、回り始める順番やタイミング"


class TennisStroke(Tennis, NotImplementedDomain):
    #: 右利きが打つときに回る向き（`swing_turn` の符号）
    turn: int
    #: 力の伝わる順序は測らない。1枚ずつ推定する手法のぶれが、体節の時間差より大きい
    chain_min_fps = float("inf")
    headline = ("contact_ahead_cm", "contact_apart_cm", "contact_height_cm", "knee_min_deg", "shoulder_turn_deg",
                "elbow_at_contact_deg", "lean_forward_deg", "lean_to_ball_deg", "forward_swing_s", "hand_speed_mps")
    #: 比べるのは1つの向きにつき6つまで。それより多いと、5本ずつでは判定できない（多重比較の補正）
    progress_metrics = headline[:8]
    unreliable_by_view = {
        "side": ("contact_apart_cm", "lean_to_ball_deg"),
        "front": ("contact_ahead_cm", "lean_forward_deg"),
        "behind": ("contact_ahead_cm", "lean_forward_deg", "contact_apart_cm", "contact_height_cm", "elbow_at_contact_deg",
                   "hand_speed_mps"),
    }
    #: 打点の図に線で描く距離と、その言い方。画面の横方向に測ったものだけ
    reach = {"side": ("contact_ahead_cm", "腰から前へ"), "front": ("contact_apart_cm", "腰から横へ")}
    plot_phases = ("takeback", "contact")
    views = {"side": "横", "front": "前（ネット側）", "behind": "後ろ"}
    report_phases = ("takeback", "contact", "finish")
    metric_labels = {
        "contact_ahead_cm": ("打点の前後", "cm", 0, "腰からネット側へ、手首までの距離"),
        "contact_apart_cm": ("打点と体の間隔", "cm", 0, "腰から横へ、手首までの距離"),
        "contact_height_cm": ("打点の高さ", "cm", 0, "低いほうの足から手首まで"),
        "knee_min_deg": ("膝の曲がり", "°", 0, "引いてから打つまで、着いている脚。小さいほど深い"),
        "shoulder_turn_deg": ("肩の回転", "°", 0, "引いたところから打点まで"),
        "elbow_at_contact_deg": ("打点の肘角", "°", 0, "大きいほど伸びている"),
        "lean_forward_deg": ("打点での体の傾き", "°", 0, "ネット側へ倒れると＋"),
        "lean_to_ball_deg": ("打点での体の傾き", "°", 0, "打つ側へ倒れると＋"),
        "forward_swing_s": ("振り出しから打点まで", "秒", 2, ""),
        "hand_speed_mps": ("手の速さ", "m/s", 1, "腰に対して。最も速いところ"),
        "both_hands_pct": ("両手で回した割合", "%", 0, "肩の回転のうち、反対の手をラケットに添えたまま回したぶん"),
        "wrap_cm": ("振り抜き", "cm", 0, "打ったあと、手首が反対の肩に最も近づいた距離。大きく振り抜くと小さい"),
    }
    phase_labels = {"takeback": "引いたところ", "contact": "打点", "finish": "振り終わり"}
    evidence_needed = (
        "前から撮った実際のストロークと、横からのバックハンドでの確認（横からはフォア6本だけ）",
        "同じ人が日を変えて撮ったときの、数字の揺れ",
        "ラケットの面と打点の位置（手首で代用している。issue 006）",
        "各指標の基準レンジを、本文を開いて確認した出典で",
    )

    # -- 利き手 ------------------------------------------------------------
    def side(self, joints: np.ndarray) -> str:
        """振った向きから決める。フォアの記録にバックが混ざると、ここが逆になる。"""
        return "R" if swing_turn(joints) * self.turn > 0 else "L"

    # -- 局面 --------------------------------------------------------------
    def _yaw(self, v: np.ndarray, kin: Kinematics) -> np.ndarray:
        """上から見た向き [deg]。振る向きに増える。"""
        up = kin.up()
        e1 = np.roll(np.abs(up), 1)
        return (self.turn if kin.side == "R" else -self.turn) * np.degrees(np.unwrap(np.arctan2(v @ np.cross(up, e1), v @ e1)))

    def _turned(self, kin: Kinematics, at: float) -> np.ndarray:
        """肩を、打点での向きから後ろへ何度ひねっているか [deg]。打点で 0。"""
        yaw = self._yaw(kin.J[:, R_SHOULDER] - kin.J[:, L_SHOULDER], kin)
        return kin.at(yaw, at) - yaw

    @staticmethod
    def _hand(kin: Kinematics) -> tuple[np.ndarray, np.ndarray]:
        """腰から見た、打つ手の位置と速度 [m/s]。"""
        r = kin.J[:, kin.idx("wrist")] - kin.J[:, PELVIS]
        return r, np.gradient(r, axis=0) * kin.fps

    def detect_phases(self, kin: Kinematics) -> dict[str, int]:
        """引いたところ → 打点 → 振り終わり。打点を先に決め、そこから前後に探す。

        振り終わりは、手が体のまわりを最も先まで回ったところ。手の速さでは決めない。腕が前に伸びたところで
        手はいったん遅くなるので、実際の6本のうち5本で、振り抜く途中を振り終わりにしていた。
        """
        r, v = self._hand(kin)
        speed = np.linalg.norm(v, axis=1)
        contact = int(np.clip(round(kin.known.get("contact", float(speed.argmax()))), 1, kin.F - 1))
        first = max(0, contact - round(LOOK_BACK_S * kin.fps))
        turned = self._turned(kin, contact)[first:contact]
        most = turned.max()
        last = min(kin.F - 1, contact + round(WRAP_S * kin.fps))
        around = self._yaw(r[contact:last + 1], kin)
        return {"takeback": first + int(np.flatnonzero(turned >= most - (1 - STILL_TURNED) * abs(most))[-1]),
                "contact": contact, "finish": contact + (int(around.argmax()) or last - contact)}

    # -- 指標 --------------------------------------------------------------
    @staticmethod
    def _hand_hidden(kin: Kinematics, at: float) -> bool:
        """打点の前後のコマで、打つ手がカメラから見て胴の向こうに隠れているか。"""
        for J in kin.J[int(at):int(at) + 2]:
            quad = J[[L_SHOULDER, R_SHOULDER, R_HIP, L_HIP], :2]
            edge = np.roll(quad, -1, axis=0) - quad
            w = J[kin.idx("wrist")]
            # 四角の各辺から内側へ何mか。回る向きで符号が変わるので、四角の中心を正に揃える
            depth = lambda p: (edge[:, 0] * (p[1] - quad[:, 1]) - edge[:, 1] * (p[0] - quad[:, 0])) / np.linalg.norm(edge, axis=1)
            inside = (depth(w) * np.sign(depth(quad.mean(axis=0)))).min()
            if inside > -BODY_MARGIN_M and w[2] > (J[NECK, 2] + J[PELVIS, 2]) / 2:      # +Z がカメラの奥
                return True
        return False

    def measure(self, kin: Kinematics, phases: dict[str, int]) -> dict:
        nan = float("nan")
        back, contact = phases["takeback"], phases["contact"]
        at = float(np.clip(kin.known.get("contact", contact), 0, kin.F - 1))
        r, v = self._hand(kin)
        J = kin.at(kin.J, at)                       # 打点の姿勢
        # 画面の横は X 軸、奥は Z 軸（どちらの復元でも。analysis/progress.py の pose_images）。
        # 上下が Y 軸でなければカメラの向きが分からないので、横の距離は出さない
        x = 0 if kin.up_ax == 1 else None
        wrist = np.full(3, nan) if x is not None and self._hand_hidden(kin, at) else J[kin.idx("wrist")]
        hand, trunk = wrist - J[PELVIS], J[NECK] - J[PELVIS]
        lean = nan if x is None else np.degrees(np.arctan2(trunk[x], kin.height(trunk)))
        # 向きは打点の1コマではなく、引いてから打つまでの動きで決める。手が隠れるコマがあっても裏返らない
        net = 0.0 if x is None else np.sign(r[contact, x] - r[back, x])
        ball = 0.0 if x is None else np.sign(r[back:contact, x].mean())
        first = max(0, contact - round(LOOK_BACK_S * kin.fps))
        turned = self._turned(kin, at)
        return {
            "domain": self.name,
            "racket_side": kin.side,
            "fps": kin.fps,
            "n_frames": kin.F,
            "phases": phases,
            "contact_ahead_cm": nan if x is None else float(hand[x] * net * 100),
            "contact_apart_cm": nan if x is None else float(abs(hand[x]) * 100),
            "contact_height_cm": float(kin.height(wrist) - kin.height(J[FOOT_IDS]).min()) * 100,
            "knee_min_deg": float(self._standing_knee(kin)[back:contact + 1].min()),
            "shoulder_turn_deg": float(turned[first:contact].max()),
            "elbow_at_contact_deg": float(joint_angle(J[None, kin.idx("shoulder")], J[None, kin.idx("elbow")], wrist[None])[0]),
            "lean_forward_deg": float(lean * net),
            "lean_to_ball_deg": float(lean * ball),
            "forward_swing_s": float((at - back) / kin.fps),
            "hand_speed_mps": float(np.linalg.norm(v, axis=1)[back:contact + 2].max()),
            "swing_turn": swing_turn(kin.J),
            **self._forehand_only(kin, turned, slice(first, back + 1), at),
        }

    def _forehand_only(self, kin: Kinematics, turned: np.ndarray, pulling: slice, at: float) -> dict:
        return {}

    @staticmethod
    def _standing_knee(kin: Kinematics) -> np.ndarray:
        """着いている脚の膝角 [deg]。両脚なら深いほう。走っていて浮いた脚は、深く曲がるので数えない。"""
        J, legs = kin.J, ((L_HIP, L_KNEE, L_ANKLE, L_FOOT), (R_HIP, R_KNEE, R_ANKLE, R_FOOT))
        angle = np.stack([joint_angle(J[:, h], J[:, k], J[:, a]) for h, k, a, _ in legs])
        low = np.stack([kin.height(J[:, [a, f]]).min(axis=1) for *_, a, f in legs])
        return np.where(low <= low.min(axis=0) + ON_GROUND_M, angle, np.inf).min(axis=0)


class TennisForehand(TennisStroke):
    name = "tennis_forehand"
    label = "テニス フォアハンド（指標のみ）"
    turn = 1
    #: 1本ずつ見るとき（お手本と並べる、AIレポート）だけ足す指標。前回との比較には入れない（`progress_metrics` と同じ理由）
    detail_metrics = ("both_hands_pct", "wrap_cm")

    def _forehand_only(self, kin: Kinematics, turned: np.ndarray, pulling: slice, at: float) -> dict:
        """両手で引けているかと、振り抜きの大きさ。バックでは意味が変わるので、フォアだけで測る。"""
        wrist, last = kin.J[:, kin.idx("wrist")], round(at + WRAP_S * kin.fps)
        (r_wrist, l_wrist), (r_shoulder, l_shoulder) = SIDED["wrist"], SIDED["shoulder"]
        gap = lambda right, left: np.linalg.norm(wrist - kin.J[:, left if kin.side == "R" else right], axis=1)
        held = turned[pulling][gap(r_wrist, l_wrist)[pulling] <= BOTH_HANDS_M]
        return {"both_hands_pct": float(100 * max(0.0, held.max(initial=0.0)) / max(turned[pulling].max(), 1e-6)),
                "wrap_cm": float("nan") if last > kin.F - 1 else float(gap(r_shoulder, l_shoulder)[round(at):last + 1].min() * 100)}


class TennisBackhand(TennisStroke):
    """片手でも両手でも同じに測る。両手のときも、打つ手は利き手（グリップの下側）。"""
    name = "tennis_backhand"
    label = "テニス バックハンド（指標のみ）"
    turn = -1
