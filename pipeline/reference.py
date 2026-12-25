"""お手本の動画を、レッスンの動画と並べられる形に直す。直すのは、速さとカメラの動き。

ネットで見つかる選手の映像は、たいていスローで、手持ちのカメラが選手を追っている。そのまま3Dにすると、
動きが遅いまま並び、止まっている足が、カメラが動いた分だけ床の上を滑る。先にここで直しておけば、
後ろの処理（`side_by_side.py`）は、三脚で撮った普通の動画として扱える。

## 速さ

スローには2種類ある。同じ絵を何枚ずつか並べたものは、1枚ずつに戻す（`repeats`）。高速撮影したものは、
1秒に何枚撮ったかを人が渡し、1秒60枚前後に間引く。動画からは分からないので、トスの球の落ち方で確かめる（issue 025）。

## カメラの動き

カメラは同じ場所で向きを変えているだけ、とみなす。背景の小さな四角がどこへ動いたかから、コマごとの向きと、
レンズの焦点距離を求める。遠くのものほど大きく写るレンズほど、向きを変えたときの絵の歪みが小さいので、
歪み方からレンズが分かる。人や影の上の四角は、背景と違う動きをするので外れる。

直した動画では、カメラが向いていなかったところが欠ける。そこは、ほかの時刻に写っていた背景で埋める。
"""
from __future__ import annotations

import io
import subprocess
from collections.abc import Iterable, Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from core.geometry import focal_px
from pipeline.people import IX, follow, read_poses
from pipeline.video import ffmpeg

#: 並べる動画のフレームレートの目安。レッスンの動画（60fps）に揃える
FPS = 60
#: 絵の変わり目を探すときの縮小サイズと、何枚ずつの繰り返しまで探すか
SMALL, MOST = 160, 16
#: 作る動画の、長い辺の上限 [px]。レッスンの動画（`strokes.extract`）と同じ。照らし合わせるときは、これ以下になるまで縮める
LONG, COARSE = 1920, 1000
#: 背景を照らし合わせる四角の大きさと間隔 [px]。ここから STILL_PX までは、縮めた絵の上での長さ
PATCH, EVERY = 64, 48
#: 合っているとみなすずれ [px]。粗く合わせてから、狭めていく
NARROW = (12, 6, 3, 1.5, 1, 1)
#: 明るさのばらつきがこれ以下の四角は、のっぺりしていて、どこへ動いたか分からない。照らし合わせの確かさの下限
PLAIN, SURE = 8, 0.1
#: これより多くの四角が合わなければ、カメラの動きを求められない
ENOUGH = 20
#: 背景がこれ以上動かなければ、カメラは止まっている [px]
STILL_PX = 1.5
#: 試すレンズ [mm、35mm 判換算]。スマホの超広角から、大きな望遠まで
LENSES = np.geomspace(13, 400, 36)
#: 欠けたところを埋める背景を、何コマから作るか
PLATE = 24
#: 背景に使わない、人のいるところ。(骨の両端, 太さ) と、端の関節のまわりの半径。どちらも、胴の長さを 1 とする
BODY = (("neck", "root", 1.1), ("l_shoulder", "l_elbow", 0.45), ("r_shoulder", "r_elbow", 0.45), ("l_elbow", "l_wrist", 0.4), ("r_elbow", "r_wrist", 0.4),
        ("l_hip", "l_knee", 0.6), ("r_hip", "r_knee", 0.6), ("l_knee", "l_ankle", 0.5), ("r_knee", "r_ankle", 0.5))
ENDS = {"nose": 0.5, "l_wrist": 0.45, "r_wrist": 0.45, "l_ankle": 0.6, "r_ankle": 0.6}


NEAREST, BILINEAR, BICUBIC = Image.Resampling.NEAREST, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC


# ---- 速さ -----------------------------------------------------------------------
def changes(video: Path) -> np.ndarray:
    """隣り合うコマの差（明るさの平均）。長さは コマ数−1。"""
    raw = ffmpeg("-i", str(video), "-vf", f"scale={SMALL}:{SMALL},format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-")
    F = np.frombuffer(raw, np.uint8).reshape(-1, SMALL, SMALL).astype(np.int16)
    return np.abs(np.diff(F, axis=0)).mean(axis=(1, 2))


def repeats(d: np.ndarray) -> tuple[int, int]:
    """(同じ絵が何枚ずつ続くか, 最初に絵が変わる位置)。繰り返しが無ければ (1, 0)。

    変わり目の差のほとんどが、それ以外の差のほとんどより、はっきり大きいことを求める。
    圧縮の都合で、同じ絵でも少しは違う（実例では 0.8 まで。本当の変わり目は 5.3 以上）。
    """
    for k in range(2, min(MOST, len(d) // 4) + 1):
        for o in range(k):
            turn = np.zeros(len(d), bool)
            turn[o::k] = True
            if np.percentile(d[turn], 10) > 5 * max(np.percentile(d[~turn], 95), 0.05):
                return k, o
    return 1, 0


def about(video: Path) -> tuple[float, tuple[int, int]]:
    """(1秒あたりの枚数, (幅, 高さ))。配信用に細切れにした MP4 は `video_info` では読めないので、ffmpeg に聞く。"""
    try:
        first = ffmpeg("-i", str(video), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-")
        return next(imageio_ffmpeg.read_frames(str(video)))["fps"], Image.open(io.BytesIO(first)).size
    except (subprocess.CalledProcessError, OSError):
        raise SystemExit(f"{video} を読めません") from None


def pictures(video: Path, rate: float, start: float, end: float | None, contact: float | None, shot: float | None) -> tuple[list[int], float]:
    """(使うコマの番号, 1秒に何枚ぶんか)。rate は動画ファイルの、shot は撮ったときの、1秒あたりの枚数。

    contact は打点の時刻で、そのコマを必ず残す。
    """
    d = changes(video)
    k, o = repeats(d)
    n, shot = len(d) + 1, shot or rate
    # 変わり目の直後は前の絵がにじむことがあるので、続いている間の真ん中を取る
    all_ = np.array([o // 2, *range(o + 1 + k // 2, n, k)] if k > 1 else range(n))
    inside = all_[(all_ >= round(start * rate)) & (all_ <= (n if end is None else round(end * rate)))]
    if len(inside) < 2:
        raise SystemExit("--start から --end までに、コマがありません")
    step = max(1, round(shot / FPS))
    first = 0 if contact is None else int(np.abs(inside - contact * rate).argmin()) % step
    return inside[first::step].tolist(), shot / step


# ---- カメラの動き -----------------------------------------------------------------
def turn(w: np.ndarray) -> np.ndarray:
    """回転ベクトル [rad] から行列へ。"""
    t = np.linalg.norm(w)
    x, y, z = w / (t or 1)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def lens_matrix(focal: float, size: tuple[int, int]) -> np.ndarray:
    return np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])


def warp(picture: Image.Image, M: np.ndarray, size: tuple[int, int], how=BICUBIC) -> Image.Image:
    """絵を置き直す。M は、置いた先の画素が、元の絵のどこから来るか（3×3）。"""
    return picture.transform(size, Image.Transform.PERSPECTIVE, (M / M[2, 2]).ravel()[:8], how)


def shifts(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """四角 (n,P,P) ごとに、a の模様が b のどこへ動いたか (n,2) と、確かさ (n,)。位相相関で、1画素より細かく読む。"""
    n, P = len(a), a.shape[1]
    window = np.hanning(P)[:, None] * np.hanning(P)
    A, B = (np.fft.rfft2((x - x.mean((1, 2), keepdims=True)) * window) for x in (a, b))
    C = np.conj(A) * B
    c = np.fft.irfft2(C / (np.abs(C) + 100), (P, P))
    y, x = np.unravel_index(c.reshape(n, -1).argmax(1), (P, P))
    i, peak = np.arange(n), c.reshape(n, -1).max(1)
    between = lambda low, high: (high - low) / (2 * (2 * peak - low - high) + 1e-9)
    dx = x + between(c[i, y, (x - 1) % P], c[i, y, (x + 1) % P])
    dy = y + between(c[i, (y - 1) % P, x], c[i, (y + 1) % P, x])
    return (np.c_[dx, dy] + P / 2) % P - P / 2, peak


def _corners(size: tuple[int, int]) -> np.ndarray:
    """照らし合わせる四角の左上 (n,2)。"""
    return np.array([(x, y) for y in range(0, size[1] - PATCH, EVERY) for x in range(0, size[0] - PATCH, EVERY)])


def _match(base: np.ndarray, picture: np.ndarray, M: np.ndarray) -> np.ndarray:
    """M で base に重ねてみた絵の、四角ごとの残りのずれから、同じ場所の組 (n, [base の x, y, 絵の x, y]) を作る。"""
    size, at = base.shape[::-1], _corners(base.shape[::-1])
    laid = np.asarray(warp(Image.fromarray(picture), M, size, BILINEAR), np.float32)
    inside = np.asarray(warp(Image.new("L", size, 255), M, size, BILINEAR))
    cut = lambda p: np.stack([p[y:y + PATCH, x:x + PATCH] for x, y in at])
    a, full = cut(base).astype(np.float32), cut(inside).min((1, 2)) > 250
    ok = full & (a.std((1, 2)) > PLAIN)
    if not ok.any():
        return np.zeros((0, 4))
    d, sure = shifts(a[ok], cut(laid)[ok])
    here, good = at[ok] + PATCH / 2, (sure > SURE) & (np.abs(d).max(1) < NARROW[0])
    there = np.c_[here + d, np.ones(len(d))] @ M.T
    return np.c_[here, there[:, :2] / there[:, 2:]][good]


def _solve(pairs: np.ndarray, w: np.ndarray, focal: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """組に合う向き（回転ベクトル）と、組ごとの残りのずれ [px]。背景と違う動きをする組は、外しながら合わせる。"""
    ray = np.c_[(pairs[:, :2] - np.array(size) / 2) / focal, np.ones(len(pairs))]

    def off(w: np.ndarray) -> np.ndarray:
        s = ray @ turn(w).T
        return s[:, :2] / s[:, 2:] * focal + np.array(size) / 2 - pairs[:, 2:]

    keep = np.ones(len(pairs), bool)
    for tol in NARROW:
        r = off(w)
        slope = np.stack([(off(w + e) - r) / 1e-6 for e in np.eye(3) * 1e-6], -1)
        w = w - np.linalg.lstsq(slope[keep].reshape(-1, 3), r[keep].ravel(), rcond=None)[0]
        keep = np.linalg.norm(off(w), axis=1) < tol
        if keep.sum() < 3:
            break
    return w, np.linalg.norm(off(w), axis=1)


def follow_camera(F: np.ndarray, focal: float | None = None) -> dict | None:
    """カメラの向きを、コマごとに求める。F は縮めた白黒の絵 (コマ, 高さ, 幅)。止まっていれば None。

    返すのは、基準のコマ（動きの真ん中）から見た向き turns [rad] (コマ,3)、焦点距離 focal [px]（どちらも縮めた絵の上で）、
    背景に残ったずれ left [px]、レンズを見積もれたか seen。
    """
    size, at = F.shape[:0:-1], _corners(F.shape[:0:-1])
    with ThreadPoolExecutor() as pool:
        # 隣のコマとのずれを足していき、だいたいの動きを知る
        cut = list(pool.map(lambda p: np.stack([p[y:y + PATCH, x:x + PATCH] for x, y in at]).astype(np.float32), F))

        def step(i: int) -> np.ndarray:
            ok = cut[i].std((1, 2)) > PLAIN
            d, sure = shifts(cut[i][ok], cut[i + 1][ok])
            return np.median(d[sure > SURE], axis=0) if (sure > SURE).any() else np.zeros(2)

        path = np.cumsum([np.zeros(2), *pool.map(step, range(len(F) - 1))], 0)
        if np.ptp(path, axis=0).max() < STILL_PX:
            return None
        middle = int(np.linalg.norm(path - (path.max(0) + path.min(0)) / 2, axis=1).argmin())
        guess = focal or focal_px(*size, 48)
        K = lens_matrix(guess, size)

        def track(i: int) -> tuple[np.ndarray, np.ndarray]:
            dx, dy = path[i] - path[middle]
            w = np.array([-dy / guess, dx / guess, 0])
            for _ in range(2):                              # 1回目は粗く、2回目は近いところから
                found = _match(F[middle], F[i], K @ turn(w) @ np.linalg.inv(K))
                if len(found) < ENOUGH:
                    raise SystemExit("カメラの動きが大きいか、背景に模様が少ないので、止められません。動きの小さいところだけに切ってください（--start と --end）")
                w = _solve(found, w, guess, size)[0]
            return found, w

        pairs, first = zip(*pool.map(track, range(len(F))))

    def fit(f: float, some: range) -> tuple[np.ndarray, np.ndarray]:
        got = [_solve(pairs[i], first[i] * guess / f, f, size) for i in some]
        return np.array([w for w, _ in got]), np.array([np.sqrt(np.mean(np.minimum(e, 2) ** 2)) for _, e in got])

    seen, every = False, range(len(F))
    if focal is None:
        tries, some = [focal_px(*size, mm) for mm in LENSES], every[::max(1, len(F) // 30)]
        cost = np.array([fit(f, some)[1].mean() for f in tries])
        i = int(cost.argmin())
        focal, seen = focal_px(*size), 0 < i < len(tries) - 1 and min(cost[0], cost[-1]) > 1.1 * cost[i]
        if seen:                                            # 谷底を、両隣との放物線で細かく読む
            low, high = cost[i - 1], cost[i + 1]
            focal = tries[i] * (tries[1] / tries[0]) ** ((low - high) / (2 * (low + high - 2 * cost[i])))
    turns, left = fit(focal, every)
    return {"turns": turns, "focal": float(focal), "left": left, "seen": bool(seen)}


def still_view(turns: np.ndarray, focal: float, size: tuple[int, int]) -> tuple[tuple[int, int], list[np.ndarray]]:
    """カメラの向きを1つに固定したときの、絵の大きさと、コマごとの、その絵から元の絵への写し方（3×3）。

    向きは、動いた範囲の真ん中にする。どのコマも切れないように、絵を広げる。
    """
    K = lens_matrix(focal, size)
    corners = np.array([[0, 0, 1], [size[0], 0, 1], [0, size[1], 1], [*size, 1.0]]) @ np.linalg.inv(K).T
    seen = np.concatenate([corners @ turn(w) for w in turns])       # 基準のコマから見た、画面の四隅の向き
    flat = seen[:, :2] / seen[:, 2:]
    x, y = (flat.max(0) + flat.min(0)) / 2
    aim = turn(np.array([-np.arctan(y), np.arctan(x), 0]))          # 真ん中を向く
    now = seen @ aim
    wide = tuple(int(np.ceil(v)) // 2 * 4 for v in np.abs(now[:, :2] / now[:, 2:]).max(0) * focal)
    return wide, [K @ turn(w) @ aim @ np.linalg.inv(lens_matrix(focal, wide)) for w in turns]


# ---- 書き出す ---------------------------------------------------------------------
def _read(video: Path, at: list[int], size: tuple[int, int], gray: bool = False) -> np.ndarray:
    """選んだコマを、その大きさで読む。"""
    picks = "+".join(f"eq(n\\,{i})" for i in at)
    raw = ffmpeg("-i", str(video), "-vf", f"select='{picks}',scale={size[0]}:{size[1]}", "-fps_mode", "passthrough",
                 "-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "-")
    return np.frombuffer(raw, np.uint8).reshape(len(at), size[1], size[0], *(() if gray else (3,)))


def _write(out: Path, pictures: Iterable[np.ndarray], size: tuple[int, int], fps: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    color = [v for k in ("colorspace", "color_primaries", "color_trc") for v in (f"-{k}", "bt709")]     # 書いておかないと、見る側で色が変わる
    with subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.6g}", "-i", "-", "-vf", "scale=out_color_matrix=bt709", *color,
                           "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE) as p:
        for picture in pictures:
            p.stdin.write(picture.tobytes())
    if p.returncode:
        raise SystemExit(f"{out} を書けませんでした")


def _outline(shown: Image.Image, person: np.ndarray) -> None:
    """人のいるところを 0 で塗る。person は1コマの2D姿勢 (15,2)。胴の長さを基準に、骨ごとに太い線を引く。"""
    at = {n: tuple(person[i]) for n, i in IX.items() if np.isfinite(person[i]).all()}
    if not {"neck", "root"} <= at.keys():
        return
    d, torso = ImageDraw.Draw(shown), float(np.hypot(*np.subtract(at["neck"], at["root"])))
    for a, b, thick in BODY:
        if a in at and b in at:
            d.line([at[a], at[b]], fill=0, width=round(thick * torso))
    for n, reach in ENDS.items():
        if n in at:
            (x, y), r = at[n], reach * torso
            d.ellipse([x - r, y - r, x + r, y + r], fill=0)


def _frame(size: tuple[int, int]) -> Image.Image:
    """絵のあるところが 255。縁の2画素は、置き直すと黒がにじむので使わない。"""
    mask = Image.new("L", size)
    mask.paste(255, (2, 2, size[0] - 2, size[1] - 2))
    return mask


def _background(F: np.ndarray, maps: list[np.ndarray], size: tuple[int, int], people: np.ndarray, pool: Executor) -> np.ndarray:
    """人の写っていない背景。何コマかを重ね、人のいるところを除いて、画素ごとに真ん中の値を取る。一度も写っていなければ黒。"""
    def layer(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shown = _frame((F.shape[2], F.shape[1]))
        inside = np.asarray(warp(shown, maps[i], size, NEAREST)) > 0
        _outline(shown, people[i])
        return np.asarray(warp(Image.fromarray(F[i]), maps[i], size)), inside, np.asarray(warp(shown, maps[i], size, NEAREST)) > 0

    some = np.unique(np.linspace(0, len(F) - 1, PLATE).round().astype(int))
    layers, inside, away = map(np.stack, zip(*pool.map(layer, some)))

    def middle(rows: slice) -> np.ndarray:
        use = np.where(away[:, rows].any(0), away[:, rows], inside[:, rows])        # ずっと人の後ろだったところは、しかたなく、そのまま使う
        order, n = np.sort(np.where(use[..., None], layers[:, rows], 255).astype(np.uint8), axis=0), use.sum(0)      # 使わない画素は、うしろに集まる
        plate = np.take_along_axis(order, (np.maximum(n - 1, 0) // 2)[None, ..., None], 0)[0]
        return np.where(n[..., None] > 0, plate, 0).astype(np.uint8)

    return np.concatenate(list(pool.map(middle, [slice(y, y + 128) for y in range(0, size[1], 128)])))


def held(F: np.ndarray, maps: list[np.ndarray], size: tuple[int, int], people: np.ndarray) -> Iterator[np.ndarray]:
    """止まったカメラの絵（`still_view`）を、1コマずつ返す。F は元の大きさの絵、people は人の2D姿勢。"""
    whole = _frame((F.shape[2], F.shape[1]))
    with ThreadPoolExecutor() as pool:
        plate = _background(F, maps, size, people, pool)

        def one(i: int) -> np.ndarray:
            shown = np.asarray(warp(whole, maps[i], size, NEAREST)) > 0
            return np.where(shown[..., None], np.asarray(warp(Image.fromarray(F[i]), maps[i], size)), plate)

        for i in range(0, len(F), 16):                      # 書くほうが追いつかないとき、絵が溜まりすぎないように
            yield from pool.map(one, range(i, min(i + 16, len(F))))


def ready(video: Path, out: Path, shot: float | None = None, start: float = 0.0, end: float | None = None,
          contact: float | None = None, lens: float | None = None) -> dict:
    """お手本の動画を、撮ったときの速さの、動かないカメラの動画にする。

    shot は撮ったときの1秒あたりの枚数（高速撮影のとき）、contact は元の動画での打点の時刻、lens は撮ったレンズ [mm]。
    返すのは、できた動画の fps・コマ数・大きさ、何倍のスローだったか slow、打点の時刻 contact、後ろの処理に渡すレンズ lens、
    見積もったレンズ guess、カメラを止めたか still、止めたあとの背景のずれ left [px]。
    """
    rate, full = about(video)
    at, fps = pictures(video, rate, start, end, contact, shot)
    size = tuple(int(v * min(1, LONG / max(full))) // 2 * 2 for v in full)
    shrink = -(-max(size) // COARSE)
    small = size[0] // shrink, size[1] // shrink
    F = _read(video, at, size)
    way = follow_camera(_read(video, at, small, gray=True), lens and focal_px(*small, lens))
    res = {"fps": fps, "frames": len(at), "slow": fps * (at[-1] - at[0]) / (len(at) - 1) / rate, "still": bool(way), "guess": None,
           "contact": None if contact is None else int(np.abs(np.array(at) - contact * rate).argmin()) / fps}
    if not way:
        _write(out, F, size, fps)
        return {**res, "size": size, "lens": lens, "left": None}
    focal = way["focal"] * size[0] / small[0]
    wide, maps = still_view(way["turns"], focal, size)
    seen = read_poses(video)["frames"]
    near = np.abs(np.array([f["t"] for f in seen]) - np.array(at)[:, None] / rate).argmin(1)
    _write(out, held(F, maps, wide, follow(seen, wait=0.5)[near] * size[0] / full[0]), wide, fps)
    known = lens is not None or way["seen"]
    # 絵を広げた分だけ、同じ焦点距離でも、短いレンズで撮ったのと同じになる
    return {**res, "size": wide, "lens": focal / focal_px(*wide, 1) if known else None,
            "guess": focal / focal_px(*size, 1) if way["seen"] else None, "left": shrink * float(np.median(way["left"]))}
