#!/usr/bin/env python3
r"""レッスンで記録した打球を、お手本の1本と横に並べて見るページのデータを作る。

    # 1. お手本がスロー加工の動画なら、撮ったときの速さに戻す（違えば何もせずに止まる）
    python tools/unslow.py slow.mp4 output_alcaraz/forehand.mp4

    # 2. 並べる。お手本の復元がまだなら、ここで行う（数分）
    python tools/compare_lesson.py --lesson s01/2026-12-03/tennis_forehand-side --clips clips/1203_img2458 \
        --ref output_alcaraz/forehand.mp4 --ref-label アルカラス --ref-contact 1.30 --name forehand

    # 3. AIレポートを付ける（`tools/coach.py`）
    python tools/coach.py --compare forehand
    # → http://127.0.0.1:8123/compare.html?set=forehand

サーブを GVHMR の復元で比べるのは `tools/make_compare.py`。ページは同じ `web/compare.html`。

## 映像と3Dを、同じ縮尺・同じ位置で並べる

どの画面も、床の下 15cm から頭上 2.25m までを写し、打点のときの腰が真ん中に来る（お手本の映像だけは、
元の画面に写っている幅のまま）。だから体の大きさも、打点が腰からどれだけ前かも、そのまま見比べられる。
走り込んだり走り抜けたりして体が枠から出る1本だけは、動き全体が入るように、映像の枠を横へずらす。

動画は体のまわりだけを切り出し、すべてのコマを単独で復号できる形で書く。3Dのコマ番号に合わせて
止めたり戻したりするので、普通の圧縮のままだと、コマを送るたびに待たされる。

## お手本の数字の扱い

- お手本は1本だけ。その選手の平均でも、正解でもない
- スロー加工の動画は、撮ったときのフレームレートが分からない（推定している）。秒と速さは並べない
- お手本の映像は、自分で見るためのもの。生徒に渡すレポート（`web/report.html`）には入れない
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis  # noqa: E402
import domains  # noqa: E402
from analysis import lesson_coach, progress  # noqa: E402
from core import surface  # noqa: E402
from core.geometry import focal_px  # noqa: E402
from core.skeleton import L_ELBOW, L_HAND, L_SHOULDER, L_WRIST, PELVIS, R_ELBOW, R_HAND, R_SHOULDER, R_WRIST  # noqa: E402
from domains.base import short  # noqa: E402
from tools import lesson  # noqa: E402
from tools.find_strokes import _ffmpeg  # noqa: E402
from tools.make_clip import _check_image_x  # noqa: E402
from tools.make_compare import sanitize  # noqa: E402
from tools.videoinfo import video_info  # noqa: E402

WEB = ROOT / "web" / "data" / "compare"
#: 画面に写す範囲 [m]。床の下から頭上まで、映像の左右、3Dの左右
BELOW, ABOVE, VIDEO_HALF, BODY_HALF = 0.15, 2.25, 1.35, 1.1
#: 関節から映像の枠の端までに残すすきま [m] と、そのために枠をずらしてよい幅 [m]
EDGE, SHIFT = 0.1, 0.5
#: 小さい画像（打点の写真）の範囲 [m]。左右と、足元から上
THUMB_HALF, THUMB_ABOVE = 0.85, 1.95


def read(joints_path: Path, video: Path, fps: float, contact: float, lens: float | None) -> dict:
    """1本ぶんの復元を読み、足を止める。contact は動画の先頭からの秒、lens は復元のときに教えたレンズ。"""
    raw = np.load(joints_path)
    _check_image_x(joints_path, raw)
    d = joints_path.parent
    try:
        V = lesson.body_surface(d)
    except FileNotFoundError:
        raise SystemExit(f"{d} に体の表面がありません。2026-12-25 より前の復元なので、フォルダを消してからやり直してください") from None
    info = video_info(str(video))
    if not info or info["frames"] != len(raw):
        raise SystemExit(f"{video} のコマ数が復元と合いません（動画 {info and info['frames']}、復元 {len(raw)}）")
    kind, size = progress.kind_of_file(joints_path), (info["width"], info["height"])
    J = lesson.steady(raw, fps, progress.METHODS[kind])
    body = None if kind == "s3" else np.load(d / "s3_joints.npy")       # 表面は SAM 3D Body のものなので、関節へ移す
    return {"video": video, "fps": fps, "contact": contact, "size": size, "focal": focal_px(*size, lens),
            "joints": J, "faces": d / "s3_faces.npy", "held": surface.hold_feet(J, V, fps, body)}


def on_video(clip: dict) -> np.ndarray:
    """関節の、映像の上での位置 [px] (F,24,2)。"""
    J, (w, h) = clip["joints"], clip["size"]
    return J[..., :2] / J[..., 2:] * clip["focal"] + [w / 2, h / 2]


def windows(clip: dict, phases: dict, half: float | None) -> tuple[list[int], list[int], float]:
    """映像から切り出す枠 [x, y, 幅, 高さ] と、小さい画像の枠 [px]。half が None なら、横は元の画面のまま。"""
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
    if half:
        seen, room = on_video(clip)[..., 0], (half - EDGE) * scale
        least, most = seen.max() - room, seen.min() + room              # 枠の真ん中を置ける範囲
        middle = np.clip(x, least, most) if least <= most else (least + most) / 2
        middle = np.clip(middle, x - SHIFT * scale, x + SHIFT * scale)
        box[0], box[2] = even(middle - half * scale), even(2 * half * scale)
    thumb = [even(x - THUMB_HALF * scale), even(floor - THUMB_ABOVE * scale), even(2 * THUMB_HALF * scale),
             even((THUMB_ABOVE + 0.08) * scale)]
    return box, thumb, scale


def crop(box: list[int], size: tuple[int, int]) -> str:
    """ffmpeg の切り出し。画面の外にはみ出す分は、黒で足す。"""
    (x, y, w, h), (W, H) = box, size
    left, top = max(0, -x), max(0, -y)
    pw, ph = max(W + left, x + left + w), max(H + top, y + top + h)
    return f"pad={pw + pw % 2}:{ph + ph % 2}:{left}:{top}:color=0x101513,crop={w}:{h}:{x + left}:{y + top}"


def write_clip(clip: dict, name: str, label: str, phases: dict, slope: float, half: float | None, out: Path) -> dict:
    """1本ぶんのファイル（動画・打点の写真・体の表面・関節）を書き、一覧に載せる項目を返す。"""
    c, fps, src = phases["contact"], clip["fps"], str(clip["video"])
    box, thumb, scale = windows(clip, phases, half)
    J, V = surface.place(clip["held"], slope, *clip["held"]["joints"][c, PELVIS, [0, 2]])
    if np.abs(V).max() > 3.27:
        # 走り込んだ始めのほうなど。int16（0.1mm 刻み）に入らない
        raise SystemExit(f"{label}: 打点から 3.2m 以上離れているコマがあります。もっと短く切ってください")
    (out / f"{name}.bin").write_bytes((V * 1e4).round().astype("<i2").tobytes())
    limit = f",scale=-2:{1080}" if box[3] > 1080 else ""
    # コマ番号で時刻を決めるので、間引きや水増しが起きないよう、1枚ずつ等間隔に並べ直す
    _ffmpeg("-i", src, "-an", "-vf", f"{crop(box, clip['size'])}{limit},setpts=N/{fps}/TB", "-r", str(fps),
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-g", "1", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out / f"{name}.mp4"))
    _ffmpeg("-i", src, "-vf", f"select='eq(n,{c})',{crop(thumb, clip['size'])},scale=240:-2", "-frames:v", "1",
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


def viewpoints(view: str, clips: list[tuple[np.ndarray, dict]], right: bool) -> list[list]:
    """3Dを見る向き [名前, カメラのある側]。1つ目が撮影と同じ向き。clips は (関節, 局面) の並び。"""
    hand = [(J[:, R_WRIST if right else L_WRIST, 0] - J[:, PELVIS, 0])[[m["takeback"], m["contact"]]] for J, m in clips]
    # 横から撮ったときは、引いてから打つまでに手が進む側がネット（domains/tennis_stroke.py）
    ways = {float(np.sign(b - a if view == "side" else b)) for a, b in hand}
    if len(ways) > 1:
        raise SystemExit("お手本と生徒の、画面の中での打つ向きが逆です。同じ側から撮った動画を使ってください")
    x = ways.pop()
    at = {"side": {"横": [0, 0, 1], "ネット側": [x, 0, 0], "後ろ": [-x, 0, 0]},
          "front": {"ネット側": [0, 0, 1], "横": [x, 0, 0], "後ろ": [0, 0, -1]},
          "behind": {"後ろ": [0, 0, 1], "横": [x, 0, 0], "ネット側": [0, 0, -1]}}[view]
    return [list(v) for v in at.items()] + [["上", [0, 1, 0]]]


def build(folder: str, clips: Path, ref: Path, ref_contact: float, ref_label: str, label: str, name: str,
          store: Path = lesson.STORE, web: Path = WEB, ref_lens: float | None = None) -> dict:
    where = Path(store) / folder
    try:
        ses = json.loads((where / "session.json").read_text())
    except FileNotFoundError:
        raise SystemExit(f"{where} に記録がありません。先に tools/lesson.py add で記録してください") from None
    choice = next(k for k in lesson.CHOICES if lesson.method_name(k) == ses["method"])
    if "sam3d" not in lesson.CHOICES[choice][0]:
        raise SystemExit(f"体の表面は SAM 3D Body から取ります。この記録（{ses['method']}）では出せません")
    d = domains.get(ses["domain"])
    if any("known" not in s for s in ses["swings"]):
        raise SystemExit("打点の時刻が記録されていません。tools/find_strokes.py で切り出したクリップを使ってください")
    print(f"生徒の {len(ses['swings'])}本を読みます")
    mine, lens, cut = [], ses.get("lens_mm"), sorted(clips.glob("*.mp4"))
    made = {lesson.folder_name(v, m, lens): v for v, m in zip(cut, lesson.check_videos(cut, ses["fps"]))}
    for s in ses["swings"]:
        joints = Path(s["source"])
        if joints.parent.name not in made:
            raise SystemExit(f"{joints.parent} を復元した動画が {clips} にありません（切り出し直すと、中身が変わります）")
        mine.append(read(joints, made[joints.parent.name], ses["fps"], s["known"]["contact"], lens))

    info = video_info(str(ref))
    if not info:
        raise SystemExit(f"{ref} を読めません")
    ref_fps = round(info["fps"], 3)
    joints = lesson.reconstruct([ref], ref.parent, choice, ref_fps, ref_lens)[0]
    pro = read(joints, ref, ref_fps, ref_contact, ref_lens)
    pm = analysis.analyze_json(pro["joints"], ref_fps, ses["domain"], known={"contact": ref_contact})["metrics"]
    if d.side_key and pm[d.side_key] != ses["swings"][0]["metrics"][d.side_key]:
        raise SystemExit("お手本の打つ手（または打ち方）が、生徒の記録と違います")

    right = pm[d.side_key] == "R"
    ways = viewpoints(ses["view"], [*((c["joints"], s["metrics"]["phases"]) for c, s in zip(mine, ses["swings"])),
                                    (pro["joints"], pm["phases"])], right)
    out = web / name
    tmp = web / f".{name}.new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    # 同じ場所に置いたカメラなら、床の傾きも同じ
    slope = surface.floor_slope([c["held"]["spots"] for c in mine])
    print(f"   カメラの傾き {np.degrees(np.arctan(slope)):+.1f}°（足の置き場所から）")
    jobs = [(c, f"mine_{i}", f"{i}本目", s["metrics"]["phases"], slope, VIDEO_HALF)
            for i, (c, s) in enumerate(zip(mine, ses["swings"]), 1)]
    jobs.append((pro, "ref", ref_label, pm["phases"], surface.floor_slope([pro["held"]["spots"]]), None))
    with ThreadPoolExecutor(4) as pool:
        items = list(pool.map(lambda j: write_clip(*j, tmp), jobs))
    (tmp / "faces.bin").write_bytes(np.load(pro["faces"]).astype("<u2").tobytes())
    (tmp / "arm.bin").write_bytes(arm_weight(pro["held"]["where"], right).tobytes())

    rows = [{**r, "ref": pm.get(r["key"])} for r in progress.table(ses)]
    res = {"name": name, "title": short(d.label), "lesson": folder, "date": ses["date"], "student": ses["student"],
           "view": short(d.views[ses["view"]]), "method": ses["method"], "faces": len(np.load(pro["faces"])),
           "phases": [{"key": k, "label": d.phase_labels[k]} for k in d.report_phases],
           "scene": {"below": BELOW, "above": ABOVE, "body_w": 2 * BODY_HALF},
           "hand": pm[d.side_key], "viewpoints": ways, "gap": getattr(d, "reach", {}).get(ses["view"]),
           "mine": {"label": label, "clips": items[:-1]}, "ref": {"label": ref_label, "clips": items[-1:]}, "rows": rows}
    clean, _ = sanitize(res)
    (tmp / "set.json").write_text(json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=1) + "\n")
    old = out / "coach.json"
    if old.exists():
        # 数字が同じなら、書いてあるAIレポートを引き継ぐ
        if lesson_coach.fits(json.loads(old.read_text()), rows):
            shutil.copy2(old, tmp / "coach.json")
        else:
            print("   ⚠️ 数字が変わったので、AIレポートを外しました。tools/coach.py --compare で作り直してください")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return clean


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lesson", required=True, help="記録の場所（lessons/ から下）。例: s01/2026-12-03/tennis_forehand-side")
    ap.add_argument("--clips", required=True, type=Path, help="tools/find_strokes.py で切り出したフォルダ")
    ap.add_argument("--ref", required=True, type=Path, help="お手本の動画。1本だけ入ったもの")
    ap.add_argument("--ref-contact", required=True, type=float, help="お手本の打点。動画の先頭からの秒")
    ap.add_argument("--ref-label", default="お手本")
    ap.add_argument("--ref-lens", type=float, help="お手本を撮ったレンズ [mm、35mm 判換算]。分からなければ付けない")
    ap.add_argument("--label", default="生徒", help="左に出る名前")
    ap.add_argument("--name", required=True, help="URL の ?set= に入れる名前")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        ap.error("--name は半角英数字と - _ だけにしてください")
    res = build(args.lesson, args.clips, args.ref, args.ref_contact, args.ref_label, args.label, args.name,
                ref_lens=args.ref_lens)
    print(f"✅ web/data/compare/{args.name}/  {res['title']} {len(res['mine']['clips'])}本 と {args.ref_label}")
    for r in res["rows"]:
        show = lambda v: "—" if v is None else f"{v:.{r['digits']}f}"
        print(f"   {r['label']}: {' '.join(map(show, r['mine']))} ／ {args.ref_label} {show(r['ref'])} {r['unit']}")
    print(f"→ http://127.0.0.1:8123/compare.html?set={args.name}")


if __name__ == "__main__":
    main()
