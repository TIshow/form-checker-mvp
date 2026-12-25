"""長い動画から、1人の打球や投球を1本ずつ見つける。スポーツごとの違いは `domains/sports.py` の表にある。

## テニス

**打球音**と**腕の速さ**が同時に立つところを打球とみなす。片方だけでは足りない。

- 音だけ: 相手の打球、ボールの弾む音、手拍子を拾う
- 腕だけ: 構え直しや素振りを拾う。打点の瞬間も数枚ずれる

打点の時刻は、音から決める。手が毎秒8mで動くので、0.02秒ずれると打点の位置が16cm変わる。
音は遅れて届くぶん（10mで約0.03秒）を、写っている大きさから距離を見積もって戻す。

フォア・バック・サーブの見分けは、2D からの**目安**。どれを復元するかを選ぶためだけに使い、記録するときは3Dで
決め直す（`domains/tennis_stroke.py`）。

## 投球

音は使わない。**腕の速さ**が立つところを投球とみなす。実際の1本では、投球の山が 26、ほかの動きは 6 以下だった。
ここで出るのはリリースのおよその時刻で、正確なコマは3Dの動きから決める（`domains/baseball_pitch.py`）。
"""
from __future__ import annotations

import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import domains
from core.audio import extract_samples
from domains.base import action, short
from domains.sports import SPORTS, Kind, Sport
from pipeline.files import digest, write_json
from pipeline.people import ANKLES, IX, POSE_HZ, WRISTS, follow, read_poses
from pipeline.video import LENS_MM, ffmpeg

# 見つけ方の既定値。後ろから 30fps で撮ったラリー（102秒・打球28本）で決めた。
MIN_SOUND = 0.6         # 打球音の鋭さ。背景は 0.1〜0.3、打球は 0.69〜1.4
MIN_ARM = 9.0           # 腕の速さ [胴の長さ/秒]。構え直しは 5 前後、打球は 10 以上、投球は 26
NEAR_S = 0.15           # 音と腕の山が、これ以内なら同じ動作とみなす
MAX_FPS = 60            # 切り出すときの上限。計測でもここまでならすので、240fps のまま復元しても、時間と費用が増えるだけ
TORSO_M = 0.5           # 肩から腰まで。距離の見積もりに使う
# レンズの焦点距離 / 画面の長辺。手元のラリー動画の2つの場面で、コートの線の寸法から逆算した（0.66 と 0.65）。
# 打った人までの距離も18本で比べ、見積もりのばらつきは9%だった。標準（1倍）レンズの値とみている。
# 0.5倍で撮ると距離を2倍ほどに見誤る
FOCAL_PER_WIDTH = 0.66
SOUND_MPS = 343.0
RATE = 22050            # 音を1秒に何回の細かさで読むか

# 復元に回せるかどうか。上の28本で、使えるものと使えないものの間にはっきり隙間があった
MAX_JUMP = 25.0         # 胴の速さ [胴の長さ/秒]。使える打球は 11 以下、場面や人の切り替わりは 46 以上
MIN_EDGE = 0.7          # 胴から画面の端まで [胴の長さ]。使える打球は 1.1 以上、切れたものは 0.4 以下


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


def hit_near(video: Path, at: float, away: float) -> float | None:
    """at の近くで打った時刻 [秒]。打球音で決める。away は、打った人までの距離 [m]。音が無いか、鋭い音が無ければ None。"""
    try:
        heard, sharp = hits(extract_samples(video, RATE), RATE)
    except subprocess.CalledProcessError:
        return None
    hit = heard - away / SOUND_MPS
    near = (np.abs(hit - at) <= NEAR_S) & (sharp >= MIN_SOUND)
    return float(hit[near][sharp[near].argmax()]) if near.any() else None


def kind_of(t: np.ndarray, P: np.ndarray, at: float, view: str, hand: str) -> str | None:
    """フォア・バック・頭上（サーブかスマッシュ）の目安。決められなければ None。"""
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


def problem(t: np.ndarray, P: np.ndarray, at: float, width: float, domain: str, view: str) -> str | None:
    """復元に回せない理由。無ければ None。domain は、記録する競技の名前。"""
    d = domains.get(domain)
    if view not in d.views:
        return f"{action(d.label)}は、{'か'.join(map(short, d.views.values()))}から撮った動画で測れる"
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


def heard(t: np.ndarray, size: np.ndarray, v: np.ndarray, sound: tuple[np.ndarray, np.ndarray], long_side: float,
          min_sound: float, min_arm: float) -> list[dict]:
    """鋭い音と、腕の速さの山が重なったところ。時刻は音から決める。"""
    found = []
    for at, strength in zip(*sound):
        i = int(np.argmin(np.abs(t - at)))
        if strength < min_sound or not np.isfinite(size[i]):
            continue
        at = float(at - sound_delay(size[i], long_side))
        arm = float(v[np.abs(t - at) <= NEAR_S].max(initial=0.0))
        if arm >= min_arm:
            found.append({"at": at, "sound": float(strength), "arm": arm})
    return found


def strokes(t: np.ndarray, P: np.ndarray, sound: tuple[np.ndarray, np.ndarray] | None, width: float, height: float,
            sport: Sport, view: str, hand: str, min_sound: float = MIN_SOUND, min_arm: float = MIN_ARM) -> list[dict]:
    """見つけた動作の一覧。at は、揃える瞬間（打点、リリース）の時刻 [秒]。sound は、音で決めるスポーツだけに要る。"""
    v, (centre, size) = arm_speed(t, P), torso(P)
    found = (heard(t, size, v, sound, max(width, height), min_sound, min_arm) if sport.by_sound else
             [{"at": float(t[i]), "arm": float(v[i])} for i in np.flatnonzero(v >= min_arm)])
    taken: list[dict] = []
    for c in sorted(found, key=lambda c: -c.get("sound", 1.0) * c["arm"]):
        if all(abs(c["at"] - k["at"]) >= sport.gap_s for k in taken):
            taken.append(c)
    for c in taken:
        c["kind"] = kind_of(t, P, c["at"], view, hand) if len(sport.kinds) > 1 else next(iter(sport.kinds))
        c["problem"] = problem(t, P, c["at"], width, sport.about(c["kind"]).domain, view)
        # 復元した人が、ここで追っていた人と同じかを後で確かめるための目印（画面に対する割合）
        i = int(np.nanargmin(np.where(np.isfinite(centre[:, 0]), np.abs(t - c["at"]), np.nan)))
        c["where"] = [float(centre[i, 0] / width), float(centre[i, 1] / height)]
    return sorted(taken, key=lambda c: c["at"])


def window(t: np.ndarray, P: np.ndarray, c: dict, kind: Kind, width: float, height: float) -> list[float]:
    """小さく見せるときに写す四角 [左, 上, 幅, 高さ]（画面に対する割合）。始めから終わりまで、体が入るように。

    正方形にする。画面に収まらなければ、足りない向きだけ短くする（`preview` が、残りを黒で埋める）。
    """
    centre, size = torso(P)
    m = (t >= c["start"]) & (t <= c["end"]) & np.isfinite(centre[:, 0])
    s, (x0, y0), (x1, y1) = np.nanmedian(size[m]), centre[m].min(0), centre[m].max(0)
    moves = x1 - x0 + 3.4 * s
    high = min(max(kind.tall * s, moves), height)
    wide = min(max(high, moves), width)
    left, top = np.clip([(x0 + x1 - wide) / 2, (y0 + y1) / 2 - kind.over * high], 0, [width - wide, height - high])
    return [float(v) for v in (left / width, top / height, wide / width, high / height)]


def preview(clip: Path, c: dict, out: Path, side: int = 240) -> None:
    """切り出した1本を、体のまわりだけの小さな動画にする。一覧で並べて動かす。"""
    x, y, w, h = c["window"]
    fit = f"scale={side}:{side}:force_original_aspect_ratio=decrease,pad={side}:{side}:-1:-1"
    ffmpeg("-i", str(clip), "-an", "-vf", f"crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},{fit},fps=30", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out))


def extract(video: Path, c: dict, out: Path, every: int = 1) -> None:
    """1本の動画にする。音があれば残す（後で打点を確かめられるように）。4K は長辺 1920 に縮め、every コマに1枚だけ使う。"""
    ffmpeg("-ss", f"{max(c['start'] - 0.002, 0):.4f}", "-i", str(video), "-t", f"{c['end'] - c['start']:.3f}",
           "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", (f"select='not(mod(n,{every}))'," if every > 1 else "")
           + "scale=w='if(gt(iw,ih),min(iw,1920),-2)':h='if(gt(iw,ih),-2,min(ih,1920))'",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac",
           str(out / c["clip"]))


def sheet(video: Path, found: list[dict], sport: Sport, t: np.ndarray, P: np.ndarray, out: Path, pool) -> None:
    """1本につき、少し前・揃える瞬間・少し後の3枚。番号は strokes.json と同じ。"""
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
        raw = ffmpeg("-ss", f"{max(at - 0.002, 0):.3f}", "-i", str(video), "-map", "0:v:0", "-frames:v", "1",
                     "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "-")
        box = [int(v) for v in (x - h, y - 0.9 * h, x + h, y + 1.1 * h)]
        return Image.open(io.BytesIO(raw)).crop(box).resize((side, side)) if raw else None

    shots = list(pool.map(picture, [c["at"] + d for c in found for d in (-0.45, 0.0, 0.3)]))
    img = Image.new("RGB", (cols * (3 * side + gap), -(-len(found) // cols) * (side + 32)), "white")
    d = ImageDraw.Draw(img)
    for n, c in enumerate(found):
        x0, y0 = n % cols * (3 * side + gap), n // cols * (side + 32)
        text = f"{c['no']}  {sport.about(c['kind']).label if c['kind'] else '種類は不明'}  {int(c['at']) // 60}:{c['at'] % 60:05.2f}"
        d.text((x0 + 4, y0 + 6), text + (f"  ✕ {c['problem']}" if c["problem"] else ""),
               fill="#b00020" if c["problem"] else "black", font=font)
        for k in range(3):
            if shots[3 * n + k]:
                img.paste(shots[3 * n + k], (x0 + k * side, y0 + 28))
    img.save(out, quality=88)


def mark_of(video: Path) -> str:
    """元の動画の印。どの動画から切り出した打球かを、記録に残す（records.add_clips）。"""
    return digest(video)[:12]


def cut(video: Path, out: Path, view: str, hand: str, lens: float | None = LENS_MM, sport: str = "tennis",
        min_sound: float = MIN_SOUND, min_arm: float = MIN_ARM, overview: bool = True) -> dict:
    """1本ずつの動画にし、strokes.json と、overview なら一覧の画像（sheet.jpg）も out に書く。返すのは strokes.json の中身。

    sport は `domains/sports.py` の表の名前。lens は、分からなければ None。
    """
    way, sound = SPORTS[sport], None
    if not video.is_file():
        raise SystemExit(f"動画がありません: {video}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} には既にファイルがあります。別の名前にしてください")
    if way.by_sound:
        try:
            sound = hits(extract_samples(video, RATE), RATE)
        except subprocess.CalledProcessError:
            raise SystemExit("音が入っていません。打点を打球音で決めているので、音のある動画が要ります") from None
    print("人の動きを見ています（動画の長さの半分ほどかかります）…", flush=True)
    data = read_poses(video)
    t, P = np.array([f["t"] for f in data["frames"]]), follow(data["frames"])
    found = strokes(t, P, sound, data["width"], data["height"], way, view, hand, min_sound, min_arm)
    if not found:
        raise SystemExit(f"{way.one}が見つかりませんでした。撮りたい人が一番大きく、足まで写っていますか。"
                         + ("打球音は入っていますか。" if way.by_sound else "") + "感度を上げる（下限を下げる）と、見つかることもあります")

    out.mkdir(parents=True, exist_ok=True)
    for n, c in enumerate(found, 1):
        # 先頭を実際のコマの時刻に揃える。揃えないと、打点の時刻が最大1コマずれる
        kind = way.about(c["kind"])
        c["start"] = float(t[max(int(np.searchsorted(t, c["at"] - kind.before)) - 1, 0)])
        c["end"] = min(float(t[-1]), c["at"] + kind.after)
        c["no"], c["at_in_clip"] = n, c["at"] - c["start"]
        c["clip"] = None if c["problem"] else f"{n:02d}_{c['kind'] or 'unknown'}.mp4"
        c["window"] = c["clip"] and [round(v, 4) for v in window(t, P, c, kind, data["width"], data["height"])]
    every = max(1, round(data["fps"] / MAX_FPS))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda c: extract(video, c, out, every), (c for c in found if c["clip"])))
        if overview:
            sheet(video, found, way, t, P, out / "sheet.jpg", pool)
    res = {"video": video.name, "mark": mark_of(video), "sport": sport, "view": view, "hand": hand, "fps": round(data["fps"] / every), "lens_mm": lens,
           "strokes": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()} for c in found]}
    write_json(out / "strokes.json", res, indent=1)
    return res
