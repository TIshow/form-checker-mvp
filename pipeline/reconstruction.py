"""動画をクラウド（Modal）で3Dにし、2つの手法の良いほうを組み合わせる。

手法を知っているのは、このファイルと `backend/`、`core/combine.py` だけ。ここから後ろは24関節だけを見る。
"""
from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from analysis import progress
from core.body import fit, place
from core.combine import combine
from core.filter import temporal_smooth, window_for
from core.geometry import focal_px
from core.surface import outline, unpack
from pipeline.files import digest, whole
from pipeline.people import person_boxes
from pipeline.video import video_info

#: クラウドで動かす復元 -> (呼び名, backend/ のモジュール, 出てくるファイルのうち、最後に書く「済み」の印)
BACKENDS = {"sam3d": ("SAM 3D Body", "reconstruct_sam3d", "s3_joints.npy"),
            "gvhmr": ("GVHMR", "reconstruct", "gv_pose.npz")}
#: --method -> (動かす復元を順番に, 記録する関節列)。GVHMR は、本人の骨格を SAM 3D Body からもらうので、1つでは動かない
CHOICES = {"both": (("sam3d", "gvhmr"), "gs_joints.npy"), "sam3d": (("sam3d",), "s3_joints.npy")}
#: 同時に動かす復元の数。Modal の無料プランで同時に使える GPU が10台
PARALLEL = 10
#: これより長い動画は、1本に何回も動作が入っているとみなして止める
MAX_SECONDS = 20
#: 1枚ずつ推定する手法は、スロー撮影だとぶれが動きを埋め尽くし、局面を取り違える
#: （実測: 打撃 240fps で接地とインパクトが 8ms 差に潰れた。core/filter.py）。
#: この fps 相当まで平滑化してから測る。60fps 以下の撮影では何も変わらない。
SMOOTH_TO_FPS = {"SAM 3D Body": 60.0}


def method_name(choice: str) -> str:
    """--method の値から、レポートに出す手法の名前。"""
    return progress.METHODS[progress.kind_of_file(CHOICES[choice][1])]


def check_videos(videos: list[Path], fps: float) -> list[str]:
    """復元の前に分かる間違いを止め、動画の中身から作った印を返す。"""
    marks: list[str] = []
    for v in videos:
        if not v.is_file():
            raise SystemExit(f"動画がありません: {v}")
        info = video_info(str(v))
        if info and info["seconds"] > MAX_SECONDS:
            raise SystemExit(f"{v} は {info['seconds']:.0f} 秒あります。1本に1回の動作だけを入れてください"
                             "（ストロークは tools/find_strokes.py、サーブは tools/find_serves.py で切り出せます）")
        if info and info["fps"] > fps + 1:
            raise SystemExit(f"{v} は {info['fps']:.0f}fps です。--fps {fps:g} では時間の指標が狂います")
        if info and info["fps"] < fps - 1:
            print(f"   {v.name}: 動画は {info['fps']:.0f}fps、撮影は {fps:g}fps（スロー撮影）として測ります")
        mark = digest(v)[:8]
        if mark in marks:
            raise SystemExit(f"同じ動画が2回入っています: {videos[marks.index(mark)]} と {v}")
        marks.append(mark)
    return marks


def folder_name(video: Path, mark: str, lens: float | None) -> str:
    """復元の結果の置き場所。動画の中身かレンズが変わったら、別の場所になる。"""
    return f"{video.stem}-{mark}" if lens is None else f"{video.stem}-{lens:g}mm-{mark}"


@contextmanager
def cloud(parts: tuple[str, ...]):
    """Modal を1回だけ起動し、動画1本を1つの手法で復元して {ファイル名: 中身} を返す関数を渡す。"""
    from modal.exception import AuthError, ConnectionError as Unreachable
    # Modal のクライアントが接続を閉じ忘れたという通知。1本ごとに出るが、結果には影響しない
    logging.getLogger("asyncio").addFilter(lambda r: "Unclosed connection" not in r.getMessage())
    mods = {p: importlib.import_module(f"backend.{BACKENDS[p][1]}") for p in parts}
    with ExitStack() as running:
        for mod in mods.values():
            try:
                running.enter_context(mod.app.run())
            except (AuthError, Unreachable) as e:
                raise SystemExit("クラウド（Modal）につながりません。ネットの接続と、サインイン（README の「準備」）を確かめてください") from e
            print(f"   処理の記録: {mod.app.get_dashboard_url()}", flush=True)
        yield lambda part, video, inputs: mods[part].reconstruct.remote(video.read_bytes(), video.name, **inputs)


def body_surface(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """SAM 3D Body が出した体の表面。頂点 (F, 頂点, 3)（関節列と同じカメラ座標 [m]）と、面ごとの頂点の番号 (面, 3)。"""
    with np.load(folder / "s3_surface.npz") as f:
        return unpack(f["packed"]) / 1e4 + np.load(folder / "s3_cam_t.npy")[:, None], f["faces"]


def inputs_for(part: str, video: Path, folder: Path, lens: float | None) -> dict:
    """その復元に、動画と一緒に渡すもの（人を囲む枠・レンズ・骨格）。folder は、その動画の結果の置き場所。

    GVHMR には、先に済ませた SAM 3D Body の結果から、体の表面をちょうど囲む枠と、本人の骨格を渡す。
    GVHMR は枠の大きさから距離を決めるので、枠が揺れると体が前後に揺れる。
    """
    if part == "sam3d":
        return {"boxes": person_boxes(video).round(1).tolist(), "lens_mm": lens}
    info = video_info(str(video))
    size = info["width"], info["height"]
    boxes = outline(body_surface(folder)[0], focal_px(*size, lens), size)
    return {"boxes": boxes.round(1).tolist(), "lens_mm": lens,
            "skeleton": fit(np.load(folder / "s3_joints.npy")).tolist()}


def reconstruct(videos: list[Path], out: Path, method: str, fps: float, lens: float | None = None,
                tell: Callable[[Path, str, str], None] = lambda video, part, state: None) -> list[Path]:
    """動画を同時に復元し、関節列のパスを動画の順に返す。lens が None なら、手法の既定値（レンズが分からない映像）。

    途中で失敗しても、もう一度実行すれば、済んだ分は飛ばす。tell は進み具合を受け取る関数で、
    (動画, BACKENDS の名前, "start" か "done" か "failed") を、いくつものスレッドから渡す。
    """
    marks, (parts, name) = check_videos(videos, fps), CHOICES[method]
    results = [out / folder_name(v, m, lens) / name for v, m in zip(videos, marks)]
    todo = [(v, r) for v, r in zip(videos, results) if not r.exists()]
    if len(todo) < len(videos):
        print(f"   {len(videos) - len(todo)}本は復元済みなので飛ばします")
    for video, result in zip(videos, results):
        if result.exists():
            for part in parts:
                tell(video, part, "done")
    for video, _ in todo:
        person_boxes(video)                         # 人が写っていない動画は、クラウドを起動する前に止める
    start, failed = time.monotonic(), []

    def run(job: tuple[Path, Path], send: Callable) -> None:
        video, result = job
        part = None
        try:
            for part in parts:
                called, _, file = BACKENDS[part]
                done = result.with_name(file)
                if not done.exists():
                    tell(video, part, "start")
                    _save(send(part, video, inputs_for(part, video, done.parent, lens)), done)
                    print(f"   ✅ {video.name} {called}（開始から {(time.monotonic() - start) / 60:.1f} 分）", flush=True)
                tell(video, part, "done")
            if method == "both":
                with np.load(result.with_name("gv_pose.npz")) as pose, whole(result) as part_file:
                    np.save(part_file, combine(place(**pose), np.load(result.with_name("s3_joints.npy")), fps))
        except Exception as e:      # 1本の失敗で、ほかの本を捨てない
            print(f"   ❌ {video.name} {called}: {type(e).__name__} {str(e)[:200]}", flush=True)
            failed.append(video.name)
            tell(video, part, "failed")

    if todo:
        print(f"{len(todo)}本を同時に復元します（数分かかります）", flush=True)
        with ThreadPoolExecutor(PARALLEL) as pool, cloud(parts) as send:
            jobs = [pool.submit(run, job, send) for job in todo]
            try:
                for job in jobs:
                    job.result()
            except BaseException:           # 途中で止められた。順番待ちを捨てて、先にクラウドを閉じる。動いている分は、そこで終わる
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    if failed:
        raise SystemExit(f"{len(failed)}本の復元に失敗したので、まだ何も記録していません（{'、'.join(sorted(failed))}）。"
                         "もう一度実行すると、失敗した分だけやり直します")
    return results


def _save(files: dict, done: Path) -> None:
    """クラウドから届いたファイルを置く。「済み」の印になる done は、最後に書く。"""
    for file in sorted(files, key=lambda n: n == done.name):
        if not file.startswith("_"):
            with whole(done.parent / file) as part:
                part.write_bytes(files[file])
    lost = int(files.get("_missing") or 0)
    if lost:
        print(f"   ⚠️ {done.parent.name}: {lost} コマで体を推定できず、前の値で埋めました", flush=True)


def steady(joints: np.ndarray, fps: float, method: str) -> np.ndarray:
    """計測と表示に使う関節列。保存するのは生のほう。"""
    return temporal_smooth(joints, window_for(fps, SMOOTH_TO_FPS.get(method)))


def check_left_right(joints_path: Path, J: np.ndarray) -> None:
    """生カメラ座標の x が画像の左右と同じ向きかを、人物検出の箱で検算する。

    表示側は「被写体はカメラの +Z 側（OpenCV）」を前提に視点を置いている。
    一度この向きを取り違えて左右逆のデモを作った。箱（画像座標）があれば
    機械的に確かめられる。

    箱の中心は、腕を広げただけでも動く。だから骨盤ではなく、**全関節を画像に写した幅の中心**と
    比べる。骨盤で比べていたときは、その場で打つバックハンドを「左右が逆」と誤って止めた
    （相関 −0.11。この方法なら +0.89。実際の18本で +0.76〜+1.00、鏡像にすると同じ大きさの負）。
    """
    bp = joints_path.with_name("s3_boxes.npy")
    if not bp.exists():
        return
    boxes = np.load(bp)
    n = min(len(boxes), len(J))
    cx = (boxes[:n, 0] + boxes[:n, 2]) / 2
    u = J[:n, :, 0] / J[:n, :, 2]
    mid = (u.min(axis=1) + u.max(axis=1)) / 2
    r = float(np.corrcoef(cx, mid)[0, 1]) if cx.std() >= 1.0 and mid.std() >= 1e-3 else 0.0
    if abs(r) < 0.5:
        print("   向きの検算: 動きが小さく、左右が映像と合うかを判定できません。目で確かめてください")
        return
    if r < 0:
        raise SystemExit(
            f"生座標の x と画像の x が逆向きです（相関 {r:+.2f}）。"
            "表示の左右が反転します。復元手法の座標系の慣習を確認してください")
    print(f"   向きの検算: 生x と 画像x の相関 {r:+.2f}（同符号。左右は映像と一致）")
