#!/usr/bin/env python3
"""ラリーの動画から、1人の打球を1本ずつ見つけて切り出す。

    python tools/find_strokes.py ~/Downloads/rally.MOV --view side --hand right --out clips/0110

`clips/0110/` に、1本ずつの動画・一覧（sheet.jpg）・`strokes.json` ができる。一覧を目で見て、
違うものがあれば番号を控え、`tools/lesson.py add --clips clips/0110 --drop 3,7` で外す。

## 撮り方

- 三脚で固定し、**撮りたい人を一番大きく、足まで**入れる。レンズは1倍（0.5倍の広角は使わない）
- 音を消さない（打球音で打点を決める）。60fps がよい。30fps では打点の前後で手が25cm動く
- **横か前から。** 後ろからでは打点の位置と肘を測れない（手が体の前に隠れる）

## なぜ切り出すのか

3D復元は1枚に1秒ほどかかる。長い動画を丸ごと渡すと時間も費用も増えるうえ、
立っているだけの区間で崩れる（`tools/find_serves.py` の冒頭）。

## 見つけ方

**打球音**と**腕の速さ**が同時に立つところを打球とみなす。片方だけでは足りない。

- 音だけ: 相手の打球、ボールの弾む音、手拍子を拾う
- 腕だけ: 構え直しや素振りを拾う。打点の瞬間も数枚ずれる

人の姿勢は macOS 標準の Vision で取る（`tools/pose2d.swift`）。**この段階では動画を外に送らない。**

## 打点の時刻

音から決める。手が毎秒8mで動くので、0.02秒ずれると打点の位置が16cm変わる。
音は遅れて届くぶん（10mで約0.03秒）を、写っている大きさから距離を見積もって戻す。

## フォア・バック・頭上の見分け

2D からの**目安**。どれを復元するかを選ぶためだけに使い、記録するときは3Dで決め直す
（`domains/tennis_stroke.py`）。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.audio import extract_samples  # noqa: E402
from core.geometry import steady_box  # noqa: E402
from tools.videoinfo import video_info  # noqa: E402

VIEWS = {"side": "横", "front": "前", "behind": "後ろ"}
KINDS = {"forehand": "フォアハンド", "backhand": "バックハンド", "overhead": "頭上（サーブ・スマッシュ）"}

# 検出の既定値。後ろから 30fps で撮ったラリー（102秒・打球28本）で決めた。
POSE_HZ = 30.0          # 姿勢を1秒に何回見るか
MIN_SOUND = 0.6         # 打球音の鋭さ。背景は 0.1〜0.3、打球は 0.69〜1.4
MIN_ARM = 9.0           # 腕の速さ [胴の長さ/秒]。構え直しは 5 前後、打球は 10 以上
NEAR_S = 0.15           # 音と腕の山が、これ以内なら同じ動作とみなす
MIN_GAP_S = 1.0         # 1人が続けて打てる最短の間隔。球の弾む音と打球を二重に拾わないため
SPAN = {None: (1.2, 0.6), "overhead": (2.4, 1.0)}   # 打点の前後に切り出す秒数。サーブは構えから入れる
TORSO_M = 0.5           # 肩から腰まで。距離の見積もりに使う
# レンズの焦点距離 / 画面の長辺。手元のラリー動画の2つの場面で、コートの線の寸法から逆算した（0.66 と 0.65）。
# 打った人までの距離も18本で比べ、見積もりのばらつきは9%だった。標準（1倍）レンズの値とみている。
# 0.5倍で撮ると距離を2倍ほどに見誤る
FOCAL_PER_WIDTH = 0.66
SOUND_MPS = 343.0
# 3D復元に教えるレンズ [mm、35mm 判換算]。スマホの1倍。別のラリー動画でも、コートの線から逆算して 23.6 だった。
# 動画に書いてある値は使わない（1倍で撮っても、超広角の 15 と書いてあることがある）
LENS_MM = 24.0
# 復元する人を囲む枠の、関節の外側の余白（左・上・右・下。枠の高さに対する割合）。頭のてっぺん、靴、手の先の分。
# 手元の7本で、人の検出器（YOLOv8）の枠と揃うように決めた
PAD = (0.09, 0.115, 0.09, 0.145)

# 復元に回せるかどうか。上の28本で、使えるものと使えないものの間にはっきり隙間があった
MAX_JUMP = 25.0         # 胴の速さ [胴の長さ/秒]。使える打球は 11 以下、場面や人の切り替わりは 46 以上
MIN_EDGE = 0.7          # 胴から画面の端まで [胴の長さ]。使える打球は 1.1 以上、切れたものは 0.4 以下


# -- 読み取り ----------------------------------------------------------------
def read_poses(video: Path) -> dict:
    """動画の人の2D姿勢。同じ動画なら2回目からは保存したものを使う。"""
    src = Path(__file__).with_name("pose2d.swift")
    cache = Path.home() / ".cache" / "form-analyzer"
    cache.mkdir(parents=True, exist_ok=True)
    version = hashlib.sha256(src.read_bytes()).hexdigest()[:8]
    exe = cache / f"pose2d-{version}"
    if not exe.exists():
        if sys.platform != "darwin":
            raise SystemExit("人の検出に macOS の Vision を使っているので、Mac で実行してください")
        subprocess.run(["swiftc", "-O", "-swift-version", "5", "-suppress-warnings", str(src), "-o", str(exe)],
                       check=True)
    st = video.stat()
    key = hashlib.sha256(f"{video.resolve()}|{st.st_size}|{st.st_mtime_ns}|{version}".encode()).hexdigest()[:16]
    out = cache / f"{key}.json"
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "pose.json"
            subprocess.run([str(exe), str(video), f"{POSE_HZ:g}", str(part)], check=True)
            out.write_bytes(part.read_bytes())
    return json.loads(out.read_text())


JOINTS = ("nose", "neck", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "root",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
IX = {n: i for i, n in enumerate(JOINTS)}
WRISTS, ANKLES = [IX["l_wrist"], IX["r_wrist"]], [IX["l_ankle"], IX["r_ankle"]]


def follow(frames: list, wait: float = 0.0) -> np.ndarray:
    """一番大きく写っている人を追い、(F, 15, 2) にする。見えない関節は NaN。

    見失ったときは、wait 秒のあいだ、ほかの人へ移らずに待つ。
    """
    out = np.full((len(frames), len(JOINTS), 2), np.nan)
    last = None                                     # (体の中心, 見えている高さ, 時刻)
    for i, f in enumerate(frames):
        best = None
        for person in f["people"]:
            p = np.array(person, float)
            xy = np.where(p[:, 2:] >= 0.15, p[:, :2], np.nan)
            seen = np.isfinite(xy[:, 0])
            if seen.sum() < 6:
                continue
            size, centre = np.ptp(xy[seen, 1]), np.nanmean(xy, axis=0)
            near = last is not None and np.linalg.norm(centre - last[0]) < last[1]
            rank = (near, size)                     # 追っている人の近くを優先し、いなければ一番大きい人
            if best is None or rank > best[0]:
                best = (rank, xy, centre, size, f["t"])
        if best and (best[0][0] or last is None or f["t"] - last[2] > wait):
            out[i], last = best[1], best[2:]
    return out


def person_boxes(video: Path) -> np.ndarray:
    """一番大きく写っている人を囲む枠 [左, 上, 右, 下] [px] を、動画のコマの順に (F, 4)。3D復元に渡す。

    復元の側で人を探させると、手法ごとに別の人を選びうる。GVHMR が使う検出器は、製品に入れられる許諾でもない。
    """
    data, info = read_poses(video), video_info(str(video))
    t, P = np.array([f["t"] for f in data["frames"]]), follow(data["frames"], wait=0.5)
    seen = np.isfinite(P[..., 0])
    if seen.any(axis=1).mean() < 0.5:
        raise SystemExit(f"{video} に人がはっきり写っていません")
    at = np.arange(info["frames"]) / info["fps"]
    # 見えない関節は、前後のコマから埋める。足首だけ見えないコマで、枠が膝までに縮まないように
    Q = np.stack([np.stack([np.interp(at, t[ok], v[ok]) for v in p.T], 1)
                  for ok, p in zip(seen.T, P.transpose(1, 0, 2)) if ok.mean() > 0.2], 1)
    (x0, y0), (x1, y1) = Q.min(1).T, Q.max(1).T
    left, top, right, bottom = (m * (y1 - y0) for m in PAD)
    return steady_box(np.stack([x0 - left, y0 - top, x1 + right, y1 + bottom], 1), (data["width"], data["height"]))


def _mid(P: np.ndarray, a: str, b: str) -> np.ndarray:
    A, B = P[:, IX[a]], P[:, IX[b]]
    return np.where(np.isnan(A), B, np.where(np.isnan(B), A, (A + B) / 2))


def torso(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(胴の中心, 胴の長さ)。長さは前後の中央値で、前かがみや見落としに揺られないようにする。"""
    sh, hip = _mid(P, "l_shoulder", "r_shoulder"), _mid(P, "l_hip", "r_hip")
    raw, half = np.linalg.norm(sh - hip, axis=1), int(POSE_HZ // 2)
    size = np.array([np.nanmedian(w) if np.isfinite(w).any() else np.nan
                     for w in (raw[max(0, i - half):i + half + 1] for i in range(len(raw)))])
    return (sh + hip) / 2, size


def arm_speed(t: np.ndarray, P: np.ndarray) -> np.ndarray:
    """速いほうの手首の速さ [胴の長さ/秒]。体ごと動いた分は引く。

    手首の左右は、ぶれや重なりで入れ替わる。入れ替わったと見たほうが動きが小さければ、そちらを採る。
    """
    centre, size = torso(P)
    W = P[:, WRISTS] - centre[:, None]
    v = np.zeros(len(t))
    for i in range(1, len(t) - 1):
        dt = t[i + 1] - t[i - 1]
        if not (size[i] > 0 and 0 < dt < 0.2):
            continue
        d = np.linalg.norm(W[i + 1][:, None] - W[i - 1][None], axis=-1) / size[i] / dt
        pairs = [[x for x in p if np.isfinite(x)] for p in ((d[0, 0], d[1, 1]), (d[0, 1], d[1, 0]))]
        pairs = [p for p in pairs if p]
        if pairs:
            v[i] = max(min(pairs, key=lambda p: sum(p) / len(p)))
    return v


def hits(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """鋭い音の時刻と、その鋭さ。背景の音との比で見るので、録音の大きさには左右されない。"""
    win, hop = 256, 64
    band = (lambda f: (f > 1000) & (f < 8000))(np.fft.rfftfreq(win, 1 / sr))
    times, rises = [], []
    for s in range(0, len(x) - 4 * win, 60 * sr):   # 1分ずつ。長い録音でも記憶を使いすぎない
        seg = np.lib.stride_tricks.sliding_window_view(x[s:s + 60 * sr + win], win)[::hop]
        S = np.abs(np.fft.rfft(seg * np.hanning(win), axis=1))[:, band]
        L = np.log1p(S / (np.median(S, axis=0) + 1e-9) / 4)
        rises.append(np.maximum(np.diff(L, axis=0), 0).mean(axis=1))
        times.append((s + np.arange(1, len(L)) * hop + win / 2) / sr)
    if not times:
        return np.zeros(0), np.zeros(0)
    at, rise = np.concatenate(times), np.concatenate(rises)
    keep: list[int] = []
    for i in np.argsort(rise)[::-1]:
        if rise[i] < 0.3:
            break
        if all(abs(at[i] - at[j]) > 0.05 for j in keep):
            keep.append(int(i))
    keep.sort()
    return at[keep], rise[keep]


def sound_delay(size_px: float, long_side: float) -> float:
    """音が届くまでの時間 [秒]。写っている胴の大きさから距離を見積もる。"""
    return FOCAL_PER_WIDTH * long_side * TORSO_M / max(size_px, 1.0) / SOUND_MPS


# -- 見分け ------------------------------------------------------------------
def kind_of(t: np.ndarray, P: np.ndarray, at: float, view: str, hand: str) -> str | None:
    """フォア・バック・頭上の目安。決められなければ None。"""
    centre, size = torso(P)
    near = np.flatnonzero(np.abs(t - at) <= 0.10)
    W = P[near][:, WRISTS]
    if not np.isfinite(W).any():
        return None
    s, neck = np.nanmedian(size[near]), np.nanmedian(P[near, IX["neck"], 1])
    if np.nanmin(W[..., 1]) < neck - 0.9 * s:
        return "overhead"
    right = 1 if hand == "right" else -1
    if view != "side":
        # 打点で手がどちら側にあるか。後ろから見れば、右利きのフォアは画面の右
        off = (W[..., 0] - centre[near, None, 0]).ravel()
        x = off[np.nanargmax(np.abs(off))] * (1 if view == "behind" else -1)
        return "forehand" if x * right > 0 else "backhand"
    # 横からでは手の左右が奥行きになって見えない。引いたときに胸と背中のどちらが見えるかで分ける。
    # 胸が見えるとき、本人の左肩は画面の右に来る
    prep = (t >= at - 0.6) & (t <= at - 0.15)
    chest = np.nanmedian(P[prep, IX["l_shoulder"], 0] - P[prep, IX["r_shoulder"], 0]) if prep.any() else np.nan
    rel = np.nanmean(P[:, WRISTS, 0], axis=1) - centre[:, 0]
    go = np.subtract(*(rel[int(np.argmin(np.abs(t - at - d)))] for d in (0.12, -0.12)))
    if not abs(chest * go) > 0:
        return None
    return "forehand" if chest * go * right > 0 else "backhand"


def problem(t: np.ndarray, P: np.ndarray, at: float, width: float) -> str | None:
    """復元に回せない理由。無ければ None。"""
    m = np.flatnonzero((t >= at - 0.6) & (t <= at + 0.3))
    centre, size = torso(P)
    c, s = centre[m], np.nanmedian(size[m])
    speed = np.linalg.norm(np.diff(c, axis=0), axis=1) / s / np.diff(t[m])
    if np.nanmax(speed, initial=0) > MAX_JUMP:
        return "途中で別の人か場面に変わる"
    if np.isfinite(c[:, 0]).mean() < 0.9:
        return "途中で見えなくなる"
    if np.nanmin(np.minimum(c[:, 0], width - c[:, 0])) < MIN_EDGE * s:
        return "画面の端で切れている"
    if np.isfinite(P[m][:, ANKLES, 0]).all(axis=1).mean() < 0.4:
        return "足が見えていない"
    return None


def strokes(t: np.ndarray, P: np.ndarray, sound: tuple[np.ndarray, np.ndarray], width: float, height: float,
            view: str, hand: str, min_sound: float = MIN_SOUND, min_arm: float = MIN_ARM) -> list[dict]:
    """打球の一覧。contact は打点の時刻 [秒]。"""
    v, (centre, size) = arm_speed(t, P), torso(P)
    found = []
    for heard, strength in zip(*sound):
        i = int(np.argmin(np.abs(t - heard)))
        if strength < min_sound or not np.isfinite(size[i]):
            continue
        at = float(heard - sound_delay(size[i], max(width, height)))
        arm = float(v[np.abs(t - at) <= NEAR_S].max(initial=0.0))
        if arm >= min_arm:
            found.append({"contact": at, "sound": float(strength), "arm": arm})
    taken: list[dict] = []
    for c in sorted(found, key=lambda c: -c["sound"] * c["arm"]):
        if all(abs(c["contact"] - k["contact"]) >= MIN_GAP_S for k in taken):
            taken.append(c)
    for c in taken:
        c["kind"] = kind_of(t, P, c["contact"], view, hand)
        c["problem"] = problem(t, P, c["contact"], width)
        # 復元した人が、ここで追っていた人と同じかを後で確かめるための目印（画面に対する割合）
        i = int(np.nanargmin(np.where(np.isfinite(centre[:, 0]), np.abs(t - c["contact"]), np.nan)))
        c["where"] = [float(centre[i, 0] / width), float(centre[i, 1] / height)]
    return sorted(taken, key=lambda c: c["contact"])


# -- 書き出し ----------------------------------------------------------------
def _ffmpeg(*args: str) -> bytes:
    import imageio_ffmpeg
    return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *args],
                          check=True, capture_output=True).stdout


def extract(video: Path, c: dict, out: Path) -> None:
    """1本の動画にする。音も残す（後で打点を確かめられるように）。4K は長辺 1920 に縮める。"""
    _ffmpeg("-ss", f"{max(c['start'] - 0.002, 0):.4f}", "-i", str(video), "-t", f"{c['end'] - c['start']:.3f}",
            "-map", "0:v:0", "-map", "0:a:0",
            "-vf", "scale=w='if(gt(iw,ih),min(iw,1920),-2)':h='if(gt(iw,ih),-2,min(ih,1920))'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(out / c["clip"]))


def sheet(video: Path, found: list[dict], t: np.ndarray, P: np.ndarray, out: Path, pool) -> None:
    """1本につき、引いたとき・打点・振り終わりの3枚。番号は strokes.json と同じ。"""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc", 15)
    except OSError:
        font = ImageFont.load_default()
    centre, size = torso(P)
    good = np.flatnonzero(np.isfinite(centre[:, 0]))
    side, cols, gap = 200, 3, 16

    def picture(at: float):
        j = good[np.argmin(np.abs(t[good] - at))]
        (x, y), h = centre[j], 2.3 * size[j]
        raw = _ffmpeg("-ss", f"{max(at, 0):.3f}", "-i", str(video), "-map", "0:v:0", "-frames:v", "1",
                      "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "-")
        box = [int(v) for v in (x - h, y - 0.9 * h, x + h, y + 1.1 * h)]
        return Image.open(io.BytesIO(raw)).crop(box).resize((side, side)) if raw else None

    shots = list(pool.map(picture, [c["contact"] + d for c in found for d in (-0.45, 0.0, 0.3)]))
    img = Image.new("RGB", (cols * (3 * side + gap), -(-len(found) // cols) * (side + 32)), "white")
    d = ImageDraw.Draw(img)
    for n, c in enumerate(found):
        x0, y0 = n % cols * (3 * side + gap), n // cols * (side + 32)
        text = f"{c['no']}  {KINDS.get(c['kind'], '種類は不明')}  {int(c['contact']) // 60}:{c['contact'] % 60:05.2f}"
        d.text((x0 + 4, y0 + 6), text + (f"  ✕ {c['problem']}" if c["problem"] else ""),
               fill="#b00020" if c["problem"] else "black", font=font)
        for k in range(3):
            if shots[3 * n + k]:
                img.paste(shots[3 * n + k], (x0 + k * side, y0 + 28))
    img.save(out, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--view", required=True, choices=VIEWS, help="カメラを置いた場所")
    ap.add_argument("--hand", required=True, choices=("right", "left"), help="利き手")
    ap.add_argument("--out", required=True, type=Path, help="切り出した動画と一覧の置き場所")
    ap.add_argument("--lens", type=float, default=LENS_MM,
                    help="撮ったレンズの焦点距離 [mm]。スマホの1倍は 24（既定）、2倍は 48")
    ap.add_argument("--min-sound", type=float, default=MIN_SOUND, help="打球音の鋭さの下限。取りこぼすときに下げる")
    ap.add_argument("--min-arm", type=float, default=MIN_ARM, help="腕の速さの下限。ボレーも拾いたいときに下げる")
    args = ap.parse_args()

    video = args.video.expanduser()
    if not video.is_file():
        raise SystemExit(f"動画がありません: {video}")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} には既にファイルがあります。別の名前にしてください")
    sr = 22050
    try:
        sound = hits(extract_samples(video, sr), sr)
    except subprocess.CalledProcessError:
        raise SystemExit("音が入っていません。打点を打球音で決めているので、音のある動画が要ります") from None
    print("人の動きを見ています（動画の長さの半分ほどかかります）…", flush=True)
    data = read_poses(video)
    t, P = np.array([f["t"] for f in data["frames"]]), follow(data["frames"])
    found = strokes(t, P, sound, data["width"], data["height"], args.view, args.hand, args.min_sound, args.min_arm)
    if not found:
        raise SystemExit("打球が見つかりませんでした。--min-sound と --min-arm を下げて試してください")

    args.out.mkdir(parents=True, exist_ok=True)
    for n, c in enumerate(found, 1):
        # 先頭を実際のコマの時刻に揃える。揃えないと、打点の時刻が最大1コマずれる
        before, after = SPAN.get(c["kind"], SPAN[None])
        c["start"] = float(t[max(int(np.searchsorted(t, c["contact"] - before)) - 1, 0)])
        c["end"] = min(float(t[-1]), c["contact"] + after)
        c["no"], c["contact_in_clip"] = n, c["contact"] - c["start"]
        c["clip"] = None if c["problem"] else f"{n:02d}_{c['kind'] or 'unknown'}.mp4"
    keep = [c for c in found if c["clip"]]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda c: extract(video, c, args.out), keep))
        sheet(video, found, t, P, args.out / "sheet.jpg", pool)
    (args.out / "strokes.json").write_text(json.dumps(
        {"video": video.name, "view": args.view, "hand": args.hand, "fps": round(data["fps"]), "lens_mm": args.lens, "strokes": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()} for c in found]},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    n = Counter(c["kind"] for c in keep)
    print("✅ " + "、".join(f"{KINDS.get(k, '種類は不明')} {v}本" for k, v in n.most_common()) + f" → {args.out}")
    if len(keep) < len(found):
        print(f"   ほかに{len(found) - len(keep)}本は、体が切れているなどの理由で切り出していません（一覧の赤い字）")
    if args.view == "behind":
        print("   後ろからなので、打点の位置と肘は測れません。測りたいときは横か前から撮ってください")
    print(f"   {args.out / 'sheet.jpg'} を見て、違うものの番号を控えてください")


if __name__ == "__main__":
    main()
