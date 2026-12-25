"""SAM 3D Body + MHR を Modal のサーバーレスGPUで動かす（issue 011、021）。

1枚ずつ見て、体の関節と表面を推測する。画面の上の位置と、体の大きさが正確。GVHMR（`reconstruct.py`）と組み合わせて
使う（`core/combine.py`）。呼ぶのは `pipeline/reconstruction.py` で、このファイルだけを動かすことは無い。

    modal run backend/reconstruct_sam3d.py::fetch_checkpoints  # はじめに1回だけ。重みを Volume へ

コードと重みは SAM License（商用可）、人体モデルの MHR は Apache-2.0（商用可）。SMPL は使わない。学習に使われた
データの出どころは、有料にする前に Meta に確かめる（issue 021 の「有料にするときにやること」）。

## なぜ GEM-X のリポジトリと Volume を使っているのか

GEM-X そのものは使っていないが（issue 021）、SAM 3D Body はそのリポジトリの中に入っていて、重みも
`nvidia/GEM-X` から取っている。**`GEM-X` という名前のものを残骸だと思って消すと、SAM 3D Body が動かなくなる。**

## 出てくるもの

- **カメラから見た座標**だけ。床や、世界の中での位置は分からない
- 1コマずつ別々に推測するので、コマの間で細かく揺れる
- 関節は MHR の70点（手の指も入る）。`core/convert.py` の `mhr70_to_smpl24()` で24関節にする。骨盤と背骨は
  MHR に無いので、ほかの関節から出している
"""

from __future__ import annotations

import modal

GEMX = "/root/GEM-X"
SAM3D = f"{GEMX}/third_party/sam-3d-body"
ASSETS = "/assets"

GEMX_COMMIT = "3299255"

# ---------------------------------------------------------------------------
# ★ ここから下の image 定義を変えると、Modal が丸ごとビルドし直す（20分以上）。
# ---------------------------------------------------------------------------
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.0-devel-ubuntu22.04", add_python="3.10"
    )
    .apt_install(
        "git", "git-lfs", "wget", "curl", "ffmpeg", "build-essential",
        "libegl1-mesa-dev", "libgl1-mesa-glx", "libglib2.0-0", "xvfb",
    )
    .run_commands(
        "git lfs install",
        f"git clone https://github.com/NVlabs/GEM-X {GEMX}",
        f"cd {GEMX} && git checkout {GEMX_COMMIT} && "
        f"git submodule update --init third_party/soma third_party/sam-3d-body",
        "pip install -U pip setuptools wheel uv",
        "pip install torch torchvision "
        "--index-url https://download.pytorch.org/whl/cu126",
        f"cd {GEMX} && pip install -e third_party/soma",
        f"cd {GEMX}/third_party/soma && git lfs pull",
        f"cd {GEMX} && CC=gcc CXX=g++ pip install -e .",
        "CC=gcc CXX=g++ pip install cloudpickle fvcore iopath pycocotools "
        "braceexpand roma 'setuptools<75'",
        "pip install onnxruntime open3d",
        f"cd {GEMX} && mkdir -p inputs && "
        f"ln -sfn {GEMX}/third_party/soma/assets inputs/soma_assets",
    )
    .env({"PYOPENGL_PLATFORM": "egl", "EGL_PLATFORM": "surfaceless"})
    .add_local_python_source("core")        # 起動のたびに手元から載せる。ここだけは、変えても作り直しにならない
)

app = modal.App("sam3d-reconstruct")
vol = modal.Volume.from_name("gemx-assets", create_if_missing=True)

CKPT = f"{ASSETS}/checkpoints/sam-3d-body-dinov3/sam3d_body.ckpt"
MHR = f"{ASSETS}/mhr_data/mhr_model.pt"

HF_REPO = "nvidia/GEM-X"
HF_FILES = [
    ("sam3d_body.ckpt", "checkpoints/sam-3d-body-dinov3"),
    ("model_config.yaml", "checkpoints/sam-3d-body-dinov3"),
    ("mhr_model.pt", "mhr_data"),
]


@app.function(image=image, volumes={ASSETS: vol}, timeout=3600)
def fetch_checkpoints():
    """SAM 3D Body と MHR の重みを Volume に取得（初回のみ）。"""
    import os

    from huggingface_hub import hf_hub_download

    for fname, sub in HF_FILES:
        dest = f"{ASSETS}/{sub}"
        os.makedirs(dest, exist_ok=True)
        p = hf_hub_download(repo_id=HF_REPO, filename=fname, local_dir=dest)
        print(f"✅ {p}  ({os.path.getsize(p) / 1e6:.0f} MB)")
    vol.commit()


@app.function(image=image, gpu="L4", volumes={ASSETS: vol}, timeout=3600)
def reconstruct(video_bytes: bytes, name: str, boxes: list, lens_mm: float | None) -> dict:
    """1本の動画を1コマずつ見て、体の関節と表面を推測し、{ファイル名: 中身} を返す。位置はカメラから見たもの（+Z が奥）。

    boxes は、復元する人を囲む枠 [左, 上, 右, 下] [px] をコマの順に並べたもの。lens_mm はレンズの焦点距離
    （35mm 判換算）で、None ならモデルの既定値。
    """
    import io
    import os
    import subprocess
    import sys
    from pathlib import Path

    import cv2
    import numpy as np
    import torch

    sys.path.insert(0, SAM3D)
    os.chdir(SAM3D)

    # **回転の印を、絵に焼き込む。** iPhone の縦撮りは、横向きの絵に「90°回す」印が付いている。印を読まない
    # 部品に渡すと、倒れた人を推測して「それらしい間違った数字」を返す。印の無い動画でも害は無いので、いつも通す。
    # 劣化なし（-qp 0）で書く。同じ動画なら、どのマシンでも同じ絵を読ませるため（`reconstruct.py`）
    src, video = "/tmp/video.mp4", "/tmp/upright.mp4"
    Path(src).write_bytes(video_bytes)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "ultrafast",
                    "-qp", "0", "-pix_fmt", "yuv420p", "-an", video], check=True)

    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from sam_3d_body.metadata.mhr70 import mhr_names

    from core.convert import mhr70_to_smpl24, verify_mhr_names
    from core.geometry import focal_px
    from core.surface import pack

    bad = verify_mhr_names(list(mhr_names))
    if bad:
        raise RuntimeError(
            "MHR のキーポイントの並びが core/convert.py の表と食い違っています。"
            f"添字を直すまで進めてはいけません（それらしい数字が出てしまう）: {bad}")

    model, model_cfg = load_sam_3d_body(CKPT, device=torch.device("cuda"), mhr_path=MHR)
    # 人を探す部品は付けない。枠は渡されている
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model, model_cfg=model_cfg,
        human_detector=None, human_segmentor=None, fov_estimator=None,
    )

    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        # **RGB で渡すこと。** 配列で渡すと RGB とみなされる。cv2 の並びは BGR なので、そのまま渡すと、赤と青が
        # 入れ替わった絵を推測させることになる。落ちも警告もせず、黙って精度だけ下がる
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"フレームを読めませんでした: {name}")
    H, W = frames[0].shape[:2]
    print(f"{name}: {len(frames)}コマ {W}x{H}")
    boxes = np.array([boxes[min(i, len(boxes) - 1)] for i in range(len(frames))], dtype=float)
    camera = {}
    if lens_mm is not None:
        f = focal_px(W, H, lens_mm)
        camera["cam_int"] = torch.tensor([[[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]], dtype=torch.float32)

    kps, verts, cams, missing = [], [], [], 0
    for i, (frame, box) in enumerate(zip(frames, boxes)):
        out = estimator.process_one_image(frame, bboxes=box.reshape(1, 4), bbox_thr=0.0, use_mask=False, **camera)
        if not out:                                                 # 推測できなかったコマは、前の値で埋める
            missing += 1
            kps.append(kps[-1] if kps else np.zeros((len(mhr_names), 3)))
            verts.append(verts[-1] if verts else np.zeros((int(np.max(estimator.faces)) + 1, 3), np.int16))
            cams.append(cams[-1] if cams else np.zeros(3))
            continue
        d = out[0]
        at = np.asarray(d["pred_cam_t"], dtype=float).reshape(3)    # 関節も表面も、体の中心から見た位置で出てくる
        kps.append(np.asarray(d["pred_keypoints_3d"], dtype=float) + at)
        cams.append(at)
        verts.append(np.round(np.asarray(d["pred_vertices"], dtype=float) * 1e4).astype(np.int16))      # 0.1mm 刻み
        if i % 20 == 0:
            print(f"  {i}/{len(frames)}")

    def packed(save, *args, **kw) -> bytes:
        buf = io.BytesIO()
        save(buf, *args, **kw)
        return buf.getvalue()

    kp = np.stack(kps)
    return {
        "s3_joints.npy": packed(np.save, mhr70_to_smpl24(kp)),
        "s3_mhr_keypoints.npy": packed(np.save, kp),                # 手と顔も入った、元の点（issue 006 用）
        "s3_boxes.npy": packed(np.save, boxes.astype(np.float32)),  # 左右が映像と合うかを、あとで検算するため
        # 体の表面。体の中心から見た位置で入れ、中心の位置は s3_cam_t.npy に分ける
        "s3_surface.npz": packed(np.savez_compressed, packed=pack(np.stack(verts)), faces=np.asarray(estimator.faces, dtype=np.uint16)),
        "s3_cam_t.npy": packed(np.save, np.stack(cams).astype(np.float32)),
        "_missing": str(missing),
    }
