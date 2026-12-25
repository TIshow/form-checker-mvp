"""レッスンの打球や投球を横に並べるページ（`web/compare.html?set=`）のデータを作る。相手は、お手本の1本か、本人のほかの1本。

## 映像と3Dを、同じ縮尺・同じ位置で並べる

どの画面も、床の下 15cm から頭上 2.25m まで（サーブは、ラケットが高く上がるので 3.1m まで）を写し、揃える瞬間
（打点、リリース）の腰が真ん中に来る。だから体の大きさも、打点が腰からどれだけ前かも、そのまま見比べられる。走り込んだり
走り抜けたりして体が枠から出る1本だけは、動き全体が入るように、映像の枠を横へずらす。お手本の映像が枠より狭いときは、
元の画面に写っている幅のまま出す。

## 投球

軸足から前足まで 1.3m あり、体も 1m 進む。3Dの枠も映像と同じ幅・同じ位置にして、投げ始めから投げ終わりまでを1つの枠に
入れる（`whole_motion`）。マウンドは捕手側へ下がっているので、床を平らにすると体のほうが傾く。体は映像のとおりに
立たせて、3Dの床のほうを、足の置き場所に合わせて傾ける（`sloping_ground`。横から撮ったときだけ）。

## 反対側から撮った動画

横から撮った動画には、ネット（捕手）が画面の右に来るものと、左に来るものがある。生徒と逆の側から撮ったものは、3Dだけを
縦の軸のまわりに180°回して、向きを揃える（`turned`）。映像は、撮ったまま出す。鏡に映すと、利き手が変わるため。

動画は体のまわりだけを切り出し、すべてのコマを単独で復号できる形で書く。3Dのコマ番号に合わせて
止めたり戻したりするので、普通の圧縮のままだと、コマを送るたびに待たされる。
"""
from __future__ import annotations

import json
import shutil
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

import analysis
import domains
from analysis import lesson_coach, progress
from core import surface
from core.geometry import focal_px
from core.skeleton import L_ELBOW, L_HAND, L_SHOULDER, L_WRIST, PELVIS, R_ELBOW, R_HAND, R_SHOULDER, R_WRIST
from domains.base import Domain, short
from pipeline.files import LESSONS, OUTPUT, PAGES, write_json
from pipeline.reconstruction import CHOICES, body_surface, check_left_right, check_videos, folder_name, method_name, reconstruct, steady
from pipeline.video import ffmpeg, video_info

#: 画面に写す範囲 [m]。床の下から頭上まで、映像の左右、3Dの左右。頭上は、競技が `headroom_m` で変えられる
BELOW, ABOVE, VIDEO_HALF, BODY_HALF = 0.15, 2.25, 1.35, 1.1
#: 関節から映像の枠の端までに残すすきま [m] と、そのために枠をずらしてよい幅 [m]
EDGE, SHIFT = 0.1, 0.5
#: 小さい画像（揃える瞬間の写真）の範囲。左右 [m] と、足元から上（頭上までの高さに対する割合）
THUMB_HALF, THUMB_ABOVE = 0.85, 0.87


class Mismatch(SystemExit):
    """お手本が、この記録と並べられない（利き手か、撮った向きが違う）。"""


@dataclass(frozen=True)
class Reference:
    """お手本の1本。at は揃える瞬間（打点、リリース）の時刻（動画の先頭からの秒）、lens は撮ったレンズ [mm]。分からなければ None。"""
    video: Path
    at: float
    label: str = "お手本"
    lens: float | None = None


def references(root: Path = OUTPUT) -> dict[str, dict]:
    """一度並べたことのあるお手本 {名前: {domain, view, hand, label, …}}。アップロードの画面で選べる。"""
    found = {f"{p.parent.name}-{p.name.removesuffix('.ref.json')}": {**json.loads(p.read_text()), "file": str(p)}
             for p in sorted(root.glob("*/*.ref.json"))}
    return {k: r for k, r in found.items() if Path(r["file"]).with_name(r["video"]).exists()}


def load_reference(about: dict) -> Reference:
    return Reference(Path(about["file"]).with_name(about["video"]), about["at"], about["label"], about["lens"])


def _remember(ref: Reference, domain: str, view: str, hand: str) -> None:
    """並べられたお手本を覚えておく。動画の隣に置くので、動画を消せば一緒に無くなる。"""
    write_json(ref.video.with_suffix(".ref.json"), {**asdict(ref), "video": ref.video.name, "domain": domain, "view": view, "hand": hand}, indent=1)


def read(joints_path: Path, video: Path, fps: float, lens: float | None) -> dict:
    """1本ぶんの復元を読み、足を止める。lens は復元のときに教えたレンズ。"""
    raw = np.load(joints_path)
    check_left_right(joints_path, raw)
    d = joints_path.parent
    V, faces = body_surface(d)
    info = video_info(str(video))
    if not info or info["frames"] != len(raw):
        raise SystemExit(f"{video} のコマ数が復元と合いません（動画 {info and info['frames']}、復元 {len(raw)}）")
    kind, size = progress.kind_of_file(joints_path), (info["width"], info["height"])
    J = steady(raw, fps, progress.METHODS[kind])
    body = None if kind == "s3" else np.load(d / "s3_joints.npy")       # 表面は SAM 3D Body のものなので、関節へ移す
    return {"video": video, "fps": fps, "size": size, "focal": focal_px(*size, lens),
            "joints": J, "faces": faces, "held": surface.hold_feet(J, V, fps, body)}


def on_video(clip: dict) -> np.ndarray:
    """関節の、映像の上での位置 [px] (F,24,2)。"""
    J, (w, h) = clip["joints"], clip["size"]
    return J[..., :2] / J[..., 2:] * clip["focal"] + [w / 2, h / 2]


def windows(clip: dict, c: int, whole: bool = False, above: float = ABOVE) -> tuple[list[int], list[int], float]:
    """映像から切り出す枠 [x, y, 幅, 高さ]、小さい画像の枠 [px]、1m が何 px か。

    c は揃える瞬間（打点、リリース）のコマ。above は、床から何mの高さまで写すか。枠の幅はどの動画も同じ。
    whole なら、元の画面が枠より狭いとき、黒い帯を足さずに元の幅のまま使う。
    """
    J, (w, h) = clip["joints"], clip["size"]
    scale = clip["focal"] / J[c, PELVIS, 2]
    x = J[c, PELVIS, 0] * scale + w / 2
    spot = surface.standing(clip["held"], c)
    floor = spot[1] / spot[2] * clip["focal"] + h / 2
    even = lambda v: int(round(v / 2)) * 2
    box = [0, even(floor - above * scale), w, even((above + BELOW) * scale)]
    if not whole or w > 2 * VIDEO_HALF * scale:
        seen, room = on_video(clip)[..., 0], (VIDEO_HALF - EDGE) * scale
        least, most = seen.max() - room, seen.min() + room              # 枠の真ん中を置ける範囲
        middle = np.clip(x, least, most) if least <= most else (least + most) / 2
        middle = np.clip(middle, x - SHIFT * scale, x + SHIFT * scale)
        box[0], box[2] = even(middle - VIDEO_HALF * scale), even(2 * VIDEO_HALF * scale)
    high = THUMB_ABOVE * above
    thumb = [even(x - THUMB_HALF * scale), even(floor - high * scale), even(2 * THUMB_HALF * scale), even((high + 0.08) * scale)]
    return box, thumb, scale


def crop(box: list[int], size: tuple[int, int]) -> str:
    """ffmpeg の切り出し。画面の外にはみ出す分は、黒で足す。"""
    (x, y, w, h), (W, H) = box, size
    left, top = max(0, -x), max(0, -y)
    pw, ph = max(W + left, x + left + w), max(H + top, y + top + h)
    return f"pad={pw + pw % 2}:{ph + ph % 2}:{left}:{top}:color=0x101513,crop={w}:{h}:{x + left}:{y + top}"


def planted(held: dict, down: Callable[[tuple[int, int, int]], bool]) -> dict:
    """映像の上で止まっている足のうち、床に着いているものだけを残す。上げた足が混じると、床の高さと傾きが狂う。"""
    on = [down(run) for run in held["runs"]]
    return {**held, "runs": [run for run, ok in zip(held["runs"], on) if ok], "spots": held["spots"][on]}


def ground(clips: list[dict], ways: list[float], sloping: bool) -> tuple[float, float]:
    """床の傾き (奥へ, 動きの向かう側へ)。どちらも、進んだ長さに対する、下がる高さの割合。ways は1本ごとの `toward`。

    1つ目は、カメラの傾き。2つ目は、地面そのものの傾き（マウンド）で、sloping のときだけ求める。
    """
    spots = [c["held"]["spots"] for c in clips]
    down = surface.floor_slope([p * [w, 1, 1] for p, w in zip(spots, ways)], 0) if sloping else 0.0
    return surface.floor_slope([p - down * w * p[:, [0]] * [0, 1, 0] for p, w in zip(spots, ways)]), down


def write_clip(clip: dict, name: str, label: str, phases: dict, out: Path, d: Domain, slope: float = 0.0, tilt: float = 0.0,
               turned: bool = False, whole: bool = False) -> dict:
    """1本ぶんのファイル（動画・揃える瞬間の写真・体の表面・関節）を書き、一覧に載せる項目を返す。

    slope はカメラの傾き、tilt は地面が画面の右へ上がっていく割合。
    """
    c, fps, src, held = phases[d.key_phase], clip["fps"], str(clip["video"]), clip["held"]
    box, thumb, scale = windows(clip, c, whole, getattr(d, "headroom_m", ABOVE))
    x, z = held["joints"][c, PELVIS, [0, 2]]
    if getattr(d, "whole_motion", False):
        x = (box[0] + box[2] / 2 - clip["size"][0] / 2) / scale         # 映像の枠の真ん中
    level = surface.standing(held, c)[0] - x
    J, V = surface.place(held, slope, x, z, tilt, level)
    if turned:
        J, V, tilt, level = J * [-1, 1, -1], V * [-1, 1, -1], -tilt, -level
    if np.abs(V).max() > 3.27:
        # 走り込んだ始めのほうなど。int16（0.1mm 刻み）に入らない
        raise SystemExit(f"{label}: {d.phase_labels[d.key_phase]}から 3.2m 以上離れているコマがあります。もっと短く切ってください")
    (out / f"{name}.bin").write_bytes(zlib.compress(surface.pack((V * 1e4).round()).tobytes()))
    limit = f",scale=-2:{1080}" if box[3] > 1080 else ""
    # コマ番号で時刻を決めるので、間引きや水増しが起きないよう、1枚ずつ等間隔に並べ直す
    ffmpeg("-i", src, "-an", "-vf", f"{crop(box, clip['size'])}{limit},setpts=N/{fps}/TB", "-r", str(fps),
           "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-g", "1", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out / f"{name}.mp4"))
    ffmpeg("-i", src, "-vf", f"select='eq(n,{c})',{crop(thumb, clip['size'])},scale=240:-2", "-frames:v", "1",
           "-q:v", "3", str(out / f"{name}.jpg"))
    drawn = (on_video(clip) - box[:2]) / box[2:]
    data = {"label": label, "fps": fps, "phases": phases, "joints": J.round(3).tolist(),
            "on_video": drawn.round(4).tolist()}
    (out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    return {"id": name, "label": label, "video_w": round(box[2] / scale, 3), **({"turned": True} if turned else {}),
            **({"floor": [round(-tilt * level, 3), round(tilt, 4)]} if tilt else {})}      # 床の、枠の真ん中での高さと、右へ上がる割合


def arm_weight(where: tuple[np.ndarray, np.ndarray], right: bool) -> np.ndarray:
    """利き腕の頂点を 255、ほかを 0。肩のところだけ、なめらかにつなぐ。"""
    bone, s = where
    a, b, c, d = (R_SHOULDER, R_ELBOW, R_WRIST, R_HAND) if right else (L_SHOULDER, L_ELBOW, L_WRIST, L_HAND)
    upper = bone == surface.BONES.index((a, b))
    lower = np.isin(bone, [surface.BONES.index((b, c)), surface.BONES.index((c, d))])
    return (np.where(upper, np.clip(s / 0.25, 0, 1), lower) * 255).round().astype(np.uint8)


def toward(view: str, J: np.ndarray, begin: int, at: int, right: bool) -> float:
    """横から撮ったならネット（捕手）、前か後ろからなら利き腕の側が、画面の右（1）と左（-1）のどちらにあるか。

    begin は、手を前へ出す前の局面（引いたところ、足上げ）のコマ、at は揃える瞬間のコマ。その間に手が進む側がネットで、
    前や後ろから見て2つのコマで手がある側が、利き腕の側。サーブの打点では手がほぼ真上に来るので、at だけでは決めない。
    """
    a, b = (J[:, R_WRIST if right else L_WRIST, 0] - J[:, PELVIS, 0])[[begin, at]]
    return float(np.sign(b - a if view == "side" else a + b))


def viewpoints(view: str, x: float, target: str) -> list[list]:
    """3Dを見る向き [名前, カメラのある側]。1つ目が撮影と同じ向き。x は `toward`、target は動きが向かう側の名前。"""
    at = {"side": {"横": [0, 0, 1], target: [x, 0, 0], "後ろ": [-x, 0, 0]},
          "front": {target: [0, 0, 1], "横": [x, 0, 0], "後ろ": [0, 0, -1]},
          "behind": {"後ろ": [0, 0, 1], "横": [x, 0, 0], target: [0, 0, -1]}}[view]
    return [list(v) for v in at.items()] + [["上", [0, 1, 0]]]


def videos_of(ses: dict) -> list[Path]:
    """記録したものの動画。中身が、復元したときと同じかも確かめる。"""
    if any("clip" not in s for s in ses["swings"]):
        raise SystemExit("関節列から直接記録したものが入っています（--joints）。映像が無いので、並べられません")
    files = [Path(s["clip"]) for s in ses["swings"]]
    for s, v, mark in zip(ses["swings"], files, check_videos(files, ses["fps"])):
        if folder_name(v, mark, ses["lens_mm"]) != Path(s["source"]).parent.name:
            raise SystemExit(f"{v} の中身が、復元したときと違います。切り出し直したなら、記録もやり直してください（tools/lesson.py add --redo）")
    return files


def build(folder: str, name: str, ref: Reference | None = None, label: str = "生徒", store: Path = LESSONS, web: Path = PAGES / "compare") -> dict:
    """記録 folder を並べたデータを web/<name>/ に作る。

    ref を渡すと、お手本の1本を右に出せる。お手本の復元がまだなら、ここで行う。渡さなければ、本人のものどうしを並べる。
    """
    where = Path(store) / folder
    try:
        ses = json.loads((where / "session.json").read_text())
    except FileNotFoundError:
        raise SystemExit(f"{where} に記録がありません。先に tools/lesson.py add で記録してください") from None
    choice = next(k for k in CHOICES if method_name(k) == ses["method"])
    d, view = domains.get(ses["domain"]), ses["view"]
    print(f"生徒の {len(ses['swings'])}{d.unit}を読みます")
    mine = [read(Path(s["source"]), v, ses["fps"], ses["lens_mm"]) for s, v in zip(ses["swings"], videos_of(ses))]
    phases = [s["metrics"]["phases"] for s in ses["swings"]]
    hand = ses["swings"][0]["metrics"][d.side_key]
    facing = lambda clip, ph: toward(view, clip["joints"], ph[d.report_phases[0]], ph[d.key_phase], hand == "R")
    ways = list(map(facing, mine, phases))
    way = max(set(ways), key=ways.count)
    if ref:
        info = video_info(str(ref.video))
        if not info:
            raise SystemExit(f"{ref.video} を読めません")
        ref_fps = round(info["fps"], 3)
        joints = reconstruct([ref.video], ref.video.parent, choice, ref_fps, ref.lens)[0]
        pro = read(joints, ref.video, ref_fps, ref.lens)
        pm = analysis.analyze(pro["joints"], ref_fps, ses["domain"], known={d.key_phase: ref.at})[0]
        if pm[d.side_key] != hand:
            raise Mismatch("お手本の利き手か、動作の種類が、生徒の記録と違います")
        if view != "side" and facing(pro, pm["phases"]) != way:
            raise Mismatch(f"お手本は、{short(d.views[view])}からではなく、反対の向きから撮った動画のようです")
    out = web / name
    tmp = web / f".{name}.new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    def jobs_for(clips: list[dict], all_phases: list[dict], names: list[tuple[str, str]], **more) -> list[partial]:
        if hasattr(d, "on_the_ground"):
            clips = [{**c, "held": planted(c["held"], partial(d.on_the_ground, hand, ph))} for c, ph in zip(clips, all_phases)]
        side = list(map(facing, clips, all_phases))
        # 同じ場所に置いたカメラなら、床の傾きも同じ
        slope, down = ground(clips, side, view == "side" and getattr(d, "sloping_ground", False))
        print(f"   カメラの傾き {np.degrees(np.arctan(slope)):+.1f}°" + (f"、{d.target}へ下る地面の傾き {np.degrees(np.arctan(down)):+.1f}°" if down else "")
              + "（足の置き場所から）")
        return [partial(write_clip, c, *name, ph, tmp, d, slope, -down * w, view == "side" and w != way, **more)
                for c, ph, name, w in zip(clips, all_phases, names, side)]

    jobs = jobs_for(mine, phases, [(f"mine_{i}", f"{i}{d.unit}目") for i in range(1, len(mine) + 1)])
    if ref:
        jobs += jobs_for([pro], [pm["phases"]], [("ref", ref.label)], whole=True)
    with ThreadPoolExecutor(4) as pool:
        items = list(pool.map(lambda job: job(), jobs))
    faces = mine[0]["faces"]                                           # 頂点と面の並びは、どの復元でも同じ
    (tmp / "faces.bin").write_bytes(faces.astype("<u2").tobytes())
    (tmp / "arm.bin").write_bytes(arm_weight(mine[0]["held"]["where"], hand == "R").tobytes())

    whole = getattr(d, "whole_motion", False)
    rows = [{**r, **({"ref": pm.get(r["key"])} if ref else {})} for r in progress.table(ses)]
    res = {"name": name, "title": short(d.label), "lesson": folder, "date": ses["date"], "student": ses["student"],
           "view": short(d.views[view]), "method": ses["method"], "faces": len(faces), "one": d.one, "unit": d.unit,
           "phases": [{"key": k, "label": d.phase_labels[k]} for k in d.report_phases], "key": d.key_phase,
           "scene": {"below": BELOW, "above": getattr(d, "headroom_m", ABOVE), "body_w": 2 * (VIDEO_HALF if whole else BODY_HALF), "follow": not whole},
           "hand": hand, "viewpoints": viewpoints(view, way, d.target), "gap": getattr(d, "reach", {}).get(view),
           "mine": {"label": label, "clips": items[:len(mine)]},
           "ref": {"label": ref.label, "clips": items[len(mine):]} if ref else None, "rows": rows}
    write_json(tmp / "set.json", res, indent=1)
    old = out / "coach.json"
    if old.exists():
        # 数字が同じなら、書いてあるAIレポートを引き継ぐ
        said = json.loads(old.read_text())
        if lesson_coach.fits(said, rows):
            write_json(tmp / "coach.json", said if ref else lesson_coach.without_reference(said), indent=2)
        else:
            print("   ⚠️ 数字が変わったので、AIレポートを外しました。作り直してください（tools/coach.py）")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    if ref:
        _remember(ref, ses["domain"], view, hand)
    return res
