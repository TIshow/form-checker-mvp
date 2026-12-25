"""レッスンの打球を横に並べるページ（`web/compare.html?set=`）のデータを作る。相手は、お手本の1本か、本人のほかの打球。

## 映像と3Dを、同じ縮尺・同じ位置で並べる

どの画面も、床の下 15cm から頭上 2.25m までを写し、打点のときの腰が真ん中に来る。だから体の大きさも、
打点が腰からどれだけ前かも、そのまま見比べられる。走り込んだり走り抜けたりして体が枠から出る1本だけは、
動き全体が入るように、映像の枠を横へずらす。お手本の映像が枠より狭いときは、元の画面に写っている幅のまま出す。

動画は体のまわりだけを切り出し、すべてのコマを単独で復号できる形で書く。3Dのコマ番号に合わせて
止めたり戻したりするので、普通の圧縮のままだと、コマを送るたびに待たされる。
"""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import analysis
import domains
from analysis import lesson_coach, progress
from core import surface
from core.geometry import focal_px
from core.skeleton import L_ELBOW, L_HAND, L_SHOULDER, L_WRIST, PELVIS, R_ELBOW, R_HAND, R_SHOULDER, R_WRIST
from domains.base import short
from pipeline.files import LESSONS, OUTPUT, PAGES, write_json
from pipeline.reconstruction import CHOICES, body_surface, check_left_right, check_videos, folder_name, method_name, reconstruct, steady
from pipeline.video import ffmpeg, video_info

#: 画面に写す範囲 [m]。床の下から頭上まで、映像の左右、3Dの左右
BELOW, ABOVE, VIDEO_HALF, BODY_HALF = 0.15, 2.25, 1.35, 1.1
#: 関節から映像の枠の端までに残すすきま [m] と、そのために枠をずらしてよい幅 [m]
EDGE, SHIFT = 0.1, 0.5
#: 小さい画像（打点の写真）の範囲 [m]。左右と、足元から上
THUMB_HALF, THUMB_ABOVE = 0.85, 1.95


class Mismatch(SystemExit):
    """お手本が、この記録と並べられない（打つ手か、撮った側が逆）。"""


@dataclass(frozen=True)
class Reference:
    """お手本の1本。contact は打点の時刻（動画の先頭からの秒）、lens は撮ったレンズ [mm]。分からなければ None。"""
    video: Path
    contact: float
    label: str = "お手本"
    lens: float | None = None


def references(root: Path = OUTPUT) -> dict[str, dict]:
    """一度並べたことのあるお手本 {名前: {domain, view, hand, label, …}}。アップロードの画面で選べる。"""
    found = {f"{p.parent.name}-{p.name.removesuffix('.ref.json')}": {**json.loads(p.read_text()), "file": str(p)}
             for p in sorted(root.glob("*/*.ref.json"))}
    return {k: r for k, r in found.items() if Path(r["file"]).with_name(r["video"]).exists()}


def load_reference(about: dict) -> Reference:
    return Reference(Path(about["file"]).with_name(about["video"]), about["contact"], about["label"], about["lens"])


def _remember(ref: Reference, domain: str, view: str, hand: str) -> None:
    """並べられたお手本を覚えておく。動画の隣に置くので、動画を消せば一緒に無くなる。"""
    write_json(ref.video.with_suffix(".ref.json"), {**asdict(ref), "video": ref.video.name, "domain": domain, "view": view, "hand": hand}, indent=1)


def read(joints_path: Path, video: Path, fps: float, contact: float, lens: float | None) -> dict:
    """1本ぶんの復元を読み、足を止める。contact は動画の先頭からの秒、lens は復元のときに教えたレンズ。"""
    raw = np.load(joints_path)
    check_left_right(joints_path, raw)
    d = joints_path.parent
    try:
        V = body_surface(d)
    except FileNotFoundError:
        raise SystemExit(f"{d} に体の表面がありません。2026-12-25 より前の復元なので、フォルダを消してからやり直してください") from None
    info = video_info(str(video))
    if not info or info["frames"] != len(raw):
        raise SystemExit(f"{video} のコマ数が復元と合いません（動画 {info and info['frames']}、復元 {len(raw)}）")
    kind, size = progress.kind_of_file(joints_path), (info["width"], info["height"])
    J = steady(raw, fps, progress.METHODS[kind])
    body = None if kind == "s3" else np.load(d / "s3_joints.npy")       # 表面は SAM 3D Body のものなので、関節へ移す
    return {"video": video, "fps": fps, "contact": contact, "size": size, "focal": focal_px(*size, lens),
            "joints": J, "faces": d / "s3_faces.npy", "held": surface.hold_feet(J, V, fps, body)}


def on_video(clip: dict) -> np.ndarray:
    """関節の、映像の上での位置 [px] (F,24,2)。"""
    J, (w, h) = clip["joints"], clip["size"]
    return J[..., :2] / J[..., 2:] * clip["focal"] + [w / 2, h / 2]


def windows(clip: dict, phases: dict, whole: bool = False) -> tuple[list[int], list[int], float]:
    """映像から切り出す枠 [x, y, 幅, 高さ] と、小さい画像の枠 [px]。

    枠の幅はどの動画も同じ。whole なら、元の画面が枠より狭いとき、黒い帯を足さずに元の幅のまま使う。
    """
    J, (w, h), held, c = clip["joints"], clip["size"], clip["held"], phases["contact"]
    z = J[c, PELVIS, 2]
    scale = clip["focal"] / z                                           # 打点での 1m が何 px か
    x = J[c, PELVIS, 0] * scale + w / 2
    # 床の高さは、打点にいちばん近いときに着いていた足で決める。走り続けていて止まった足が無ければ、打点でいちばん低い点
    V = held["vertices"][c]
    spot = min(zip(held["runs"], held["spots"]), key=lambda p: max(p[0][1] - c, c - p[0][2], 0),
               default=(None, V[V[:, 1].argmax()]))[1]
    floor = spot[1] / spot[2] * clip["focal"] + h / 2
    even = lambda v: int(round(v / 2)) * 2
    box = [0, even(floor - ABOVE * scale), w, even((ABOVE + BELOW) * scale)]
    if not whole or w > 2 * VIDEO_HALF * scale:
        seen, room = on_video(clip)[..., 0], (VIDEO_HALF - EDGE) * scale
        least, most = seen.max() - room, seen.min() + room              # 枠の真ん中を置ける範囲
        middle = np.clip(x, least, most) if least <= most else (least + most) / 2
        middle = np.clip(middle, x - SHIFT * scale, x + SHIFT * scale)
        box[0], box[2] = even(middle - VIDEO_HALF * scale), even(2 * VIDEO_HALF * scale)
    thumb = [even(x - THUMB_HALF * scale), even(floor - THUMB_ABOVE * scale), even(2 * THUMB_HALF * scale),
             even((THUMB_ABOVE + 0.08) * scale)]
    return box, thumb, scale


def crop(box: list[int], size: tuple[int, int]) -> str:
    """ffmpeg の切り出し。画面の外にはみ出す分は、黒で足す。"""
    (x, y, w, h), (W, H) = box, size
    left, top = max(0, -x), max(0, -y)
    pw, ph = max(W + left, x + left + w), max(H + top, y + top + h)
    return f"pad={pw + pw % 2}:{ph + ph % 2}:{left}:{top}:color=0x101513,crop={w}:{h}:{x + left}:{y + top}"


def write_clip(clip: dict, name: str, label: str, phases: dict, slope: float, whole: bool, out: Path) -> dict:
    """1本ぶんのファイル（動画・打点の写真・体の表面・関節）を書き、一覧に載せる項目を返す。"""
    c, fps, src = phases["contact"], clip["fps"], str(clip["video"])
    box, thumb, scale = windows(clip, phases, whole)
    J, V = surface.place(clip["held"], slope, *clip["held"]["joints"][c, PELVIS, [0, 2]])
    if np.abs(V).max() > 3.27:
        # 走り込んだ始めのほうなど。int16（0.1mm 刻み）に入らない
        raise SystemExit(f"{label}: 打点から 3.2m 以上離れているコマがあります。もっと短く切ってください")
    (out / f"{name}.bin").write_bytes((V * 1e4).round().astype("<i2").tobytes())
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
    return {"id": name, "label": label, "video_w": round(box[2] / scale, 3)}


def arm_weight(where: tuple[np.ndarray, np.ndarray], right: bool) -> np.ndarray:
    """打つ腕の頂点を 255、ほかを 0。肩のところだけ、なめらかにつなぐ。"""
    bone, s = where
    a, b, c, d = (R_SHOULDER, R_ELBOW, R_WRIST, R_HAND) if right else (L_SHOULDER, L_ELBOW, L_WRIST, L_HAND)
    upper = bone == surface.BONES.index((a, b))
    lower = np.isin(bone, [surface.BONES.index((b, c)), surface.BONES.index((c, d))])
    return (np.where(upper, np.clip(s / 0.25, 0, 1), lower) * 255).round().astype(np.uint8)


def toward(view: str, J: np.ndarray, phases: dict, right: bool) -> float:
    """横から撮ったならネット、前か後ろからなら打つ側が、画面の右（1）と左（-1）のどちらにあるか。"""
    a, b = (J[:, R_WRIST if right else L_WRIST, 0] - J[:, PELVIS, 0])[[phases["takeback"], phases["contact"]]]
    return float(np.sign(b - a if view == "side" else b))      # 引いてから打つまでに手が進む側がネット（domains/tennis_stroke.py）


def viewpoints(view: str, x: float) -> list[list]:
    """3Dを見る向き [名前, カメラのある側]。1つ目が撮影と同じ向き。x は `toward`。"""
    at = {"side": {"横": [0, 0, 1], "ネット側": [x, 0, 0], "後ろ": [-x, 0, 0]},
          "front": {"ネット側": [0, 0, 1], "横": [x, 0, 0], "後ろ": [0, 0, -1]},
          "behind": {"後ろ": [0, 0, 1], "横": [x, 0, 0], "ネット側": [0, 0, -1]}}[view]
    return [list(v) for v in at.items()] + [["上", [0, 1, 0]]]


def videos_of(ses: dict, clips: Path | None) -> list[Path]:
    """記録の打球の、切り出した動画。中身が復元したときと同じかも確かめる。clips は、置き場所を記録していない古い記録のためのもの。"""
    if clips:
        files = sorted(clips.glob("*.mp4"))
    elif all("clip" in s for s in ses["swings"]):
        files = [Path(s["clip"]) for s in ses["swings"]]
    else:
        raise SystemExit("切り出した動画の場所が記録されていません。--clips で、切り出したフォルダを渡してください")
    made = {folder_name(v, m, ses.get("lens_mm")): v for v, m in zip(files, check_videos(files, ses["fps"]))}
    want = [Path(s["source"]).parent.name for s in ses["swings"]]
    for w in want:
        if w not in made:
            raise SystemExit(f"{w} を復元した動画が見つかりません（切り出し直すと、中身が変わります）")
    return [made[w] for w in want]


def build(folder: str, name: str, ref: Reference | None = None, clips: Path | None = None, label: str = "生徒",
          store: Path = LESSONS, web: Path = PAGES / "compare") -> dict:
    """記録 folder の打球を並べたデータを web/<name>/ に作る。

    ref を渡すと、お手本の1本を右に出せる。お手本の復元がまだなら、ここで行う。渡さなければ、本人の打球どうしを並べる。
    """
    where = Path(store) / folder
    try:
        ses = json.loads((where / "session.json").read_text())
    except FileNotFoundError:
        raise SystemExit(f"{where} に記録がありません。先に tools/lesson.py add で記録してください") from None
    choice = next(k for k in CHOICES if method_name(k) == ses["method"])
    if "sam3d" not in CHOICES[choice][0]:
        raise SystemExit(f"体の表面は SAM 3D Body から取ります。この記録（{ses['method']}）では出せません")
    d = domains.get(ses["domain"])
    if any("known" not in s for s in ses["swings"]):
        raise SystemExit("打点の時刻が記録されていません。tools/find_strokes.py で切り出したクリップを使ってください")
    print(f"生徒の {len(ses['swings'])}本を読みます")
    mine = [read(Path(s["source"]), v, ses["fps"], s["known"]["contact"], ses.get("lens_mm"))
            for s, v in zip(ses["swings"], videos_of(ses, clips))]
    hand = ses["swings"][0]["metrics"][d.side_key]
    ways = [toward(ses["view"], c["joints"], s["metrics"]["phases"], hand == "R") for c, s in zip(mine, ses["swings"])]
    way = max(set(ways), key=ways.count)
    if len(set(ways)) > 1:
        print(f"   ⚠️ 反対側から撮った打球が混ざっています（{'、'.join(f'{i}本目' for i, w in enumerate(ways, 1) if w != way)}）。3Dの向きが揃いません")
    if ref:
        info = video_info(str(ref.video))
        if not info:
            raise SystemExit(f"{ref.video} を読めません")
        ref_fps = round(info["fps"], 3)
        joints = reconstruct([ref.video], ref.video.parent, choice, ref_fps, ref.lens)[0]
        pro = read(joints, ref.video, ref_fps, ref.contact, ref.lens)
        pm = analysis.analyze_json(pro["joints"], ref_fps, ses["domain"], known={"contact": ref.contact})["metrics"]
        if pm[d.side_key] != hand:
            raise Mismatch("お手本の打つ手（または打ち方）が、生徒の記録と違います")
        if toward(ses["view"], pro["joints"], pm["phases"], hand == "R") != way:
            raise Mismatch("お手本と生徒の、画面の中での打つ向きが逆です。同じ側から撮った動画を使ってください")
    out = web / name
    tmp = web / f".{name}.new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    # 同じ場所に置いたカメラなら、床の傾きも同じ
    slope = surface.floor_slope([c["held"]["spots"] for c in mine])
    print(f"   カメラの傾き {np.degrees(np.arctan(slope)):+.1f}°（足の置き場所から）")
    jobs = [(c, f"mine_{i}", f"{i}本目", s["metrics"]["phases"], slope, False)
            for i, (c, s) in enumerate(zip(mine, ses["swings"]), 1)]
    if ref:
        jobs.append((pro, "ref", ref.label, pm["phases"], surface.floor_slope([pro["held"]["spots"]]), True))
    with ThreadPoolExecutor(4) as pool:
        items = list(pool.map(lambda j: write_clip(*j, tmp), jobs))
    faces = np.load(jobs[-1][0]["faces"])                              # 頂点と面の並びは、どの復元でも同じ
    (tmp / "faces.bin").write_bytes(faces.astype("<u2").tobytes())
    (tmp / "arm.bin").write_bytes(arm_weight(jobs[-1][0]["held"]["where"], hand == "R").tobytes())

    rows = [{**r, **({"ref": pm.get(r["key"])} if ref else {})} for r in progress.table(ses)]
    res = {"name": name, "title": short(d.label), "lesson": folder, "date": ses["date"], "student": ses["student"],
           "view": short(d.views[ses["view"]]), "method": ses["method"], "faces": len(faces),
           "phases": [{"key": k, "label": d.phase_labels[k]} for k in d.report_phases],
           "scene": {"below": BELOW, "above": ABOVE, "body_w": 2 * BODY_HALF},
           "hand": hand, "viewpoints": viewpoints(ses["view"], way), "gap": getattr(d, "reach", {}).get(ses["view"]),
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
        _remember(ref, ses["domain"], ses["view"], hand)
    return res
