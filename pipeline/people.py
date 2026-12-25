"""動画に写っている人の、画面の上での姿勢（2D）と、人を囲む枠。

macOS 標準の Vision で取る（`pose2d.swift`）。**この段階では動画を外に送らない。**
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from core.geometry import steady_box
from pipeline.video import video_info

#: 姿勢を1秒に何回見るか
POSE_HZ = 30.0
#: 復元する人を囲む枠の、関節の外側の余白（左・上・右・下。枠の高さに対する割合）。頭のてっぺん、靴、手の先の分。
#: 手元の7本で、人の検出器（YOLOv8）の枠と揃うように決めた
PAD = (0.09, 0.115, 0.09, 0.145)
#: Vision の関節の並び（`pose2d.swift` と同じ順）
JOINTS = ("nose", "neck", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "root",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
IX = {n: i for i, n in enumerate(JOINTS)}
WRISTS, ANKLES = [IX["l_wrist"], IX["r_wrist"]], [IX["l_ankle"], IX["r_ankle"]]


def _kept(video: Path) -> tuple[Path, Path, Path]:
    """(姿勢を見るプログラムの元, 組み立てたもの, この動画の姿勢を取っておく場所)。"""
    src, cache, st = Path(__file__).with_name("pose2d.swift"), Path.home() / ".cache" / "form-analyzer", video.stat()
    version = hashlib.sha256(src.read_bytes()).hexdigest()[:8]
    key = hashlib.sha256(f"{video.resolve()}|{st.st_size}|{st.st_mtime_ns}|{version}".encode()).hexdigest()[:16]
    return src, cache / f"pose2d-{version}", cache / f"{key}.json"


def read_poses(video: Path) -> dict:
    """動画の人の2D姿勢。同じ動画なら2回目からは保存したものを使う。"""
    src, exe, out = _kept(video)
    exe.parent.mkdir(parents=True, exist_ok=True)
    if not exe.exists():
        if sys.platform != "darwin":
            raise SystemExit("人の検出に macOS の Vision を使っているので、Mac で実行してください")
        subprocess.run(["swiftc", "-O", "-swift-version", "5", "-suppress-warnings", str(src), "-o", str(exe)],
                       check=True)
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "pose.json"
            subprocess.run([str(exe), str(video), f"{POSE_HZ:g}", str(part)], check=True)
            out.write_bytes(part.read_bytes())
    return json.loads(out.read_text())


def discard(video: Path) -> None:
    """動画を消す。取っておいた姿勢も一緒に。"""
    if video.exists():
        _kept(video)[2].unlink(missing_ok=True)
        video.unlink()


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
        raise SystemExit(f"{video.name} に人がはっきり写っていません")
    at = np.arange(info["frames"]) / info["fps"]
    # 見えない関節は、前後のコマから埋める。足首だけ見えないコマで、枠が膝までに縮まないように
    Q = np.stack([np.stack([np.interp(at, t[ok], v[ok]) for v in p.T], 1)
                  for ok, p in zip(seen.T, P.transpose(1, 0, 2)) if ok.mean() > 0.2], 1)
    (x0, y0), (x1, y1) = Q.min(1).T, Q.max(1).T
    left, top, right, bottom = (m * (y1 - y0) for m in PAD)
    return steady_box(np.stack([x0 - left, y0 - top, x1 + right, y1 + bottom], 1), (data["width"], data["height"]))
