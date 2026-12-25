"""GVHMR を Modal のサーバーレスGPUで動かす（issue 002、026）。

動き全体を見て、関節の角度と体の位置を推測する。SAM 3D Body（`reconstruct_sam3d.py`）と組み合わせて使う
（`core/combine.py`）。呼ぶのは `pipeline/reconstruction.py` で、このファイルだけを動かすことは無い。

    modal run backend/reconstruct.py::fetch_checkpoints        # はじめに1回だけ。重みを Volume へ

## 人体モデル（SMPL / SMPL-X）を使わない

GVHMR が推測するのは関節の角度。公式の手順は、それを関節の位置に直すところと、足を止める仕上げで、人体モデル
SMPL-X を読む。商用で使うには別の契約が要るモデルなので、読むところを、本人の骨格（`core/body.py`）に差し替える。
GVHMR に付いている SMPL のファイルも、環境に入れない。

## 渡す動画

カメラが止まっていて、1回の動作だけが入っていること。前後に立っているだけの時間が長いと、動作のほうの結果まで
崩れる（issue 002）。`pipeline/` の流れでは、どちらも先に済ませてある。
"""

from __future__ import annotations

import modal

GVHMR = "/root/GVHMR"
ASSETS = "/assets"  # Volume のマウント先。中に checkpoints/ がある
#: GVHMR の版（2026-12-14 の最新版）。この版から、登録すれば商用にも使える（issue 009）。変えても、作り直しは最後の数行だけで済む
COMMIT = "07baa88d928103957f43689edb19abf5a8fba2f5"

# --------------------------------------------------------------------------
# Image — 復元に使う部品だけを、動くことを確かめた版で入れる。
#   GVHMR の requirements.txt は使わない。学習・描画・人体モデル・YOLO（AGPL）まで入るため
# --------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg")
    .pip_install(
        "torch==2.3.0+cu121", "torchvision==0.18.0+cu121", "numpy==1.23.5", "scipy==1.15.3",
        "opencv-python-headless==4.11.0.86", "timm==0.9.12", "einops==0.8.2", "pytorch-lightning==2.6.5",
        "hydra-core==1.3.0", "hydra-zen==0.16.0", "omegaconf==2.3.1", "yacs==0.1.8", "colorlog==6.12.0",
        "ffmpeg-python==0.2.0", "imageio==2.34.1", "av==13.0.0", "wis3d==1.0.1",
        "fvcore==0.1.5.post20221221", "iopath==0.1.10", "huggingface_hub==1.24.0",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install("https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/"
                 "pytorch3d-0.7.6-cp310-cp310-linux_x86_64.whl")
    .run_commands(
        f"git clone -q https://github.com/zju3dv/GVHMR {GVHMR} && cd {GVHMR} && git checkout -q {COMMIT}"
        # SMPL のファイルと、それを読むプログラムを、この行の中で消す（環境のどこにも残らない）
        " && rm -rf .git hmr4d/utils/body_model hmr4d/utils/smplx_utils.py hmr4d/network/hmr2/utils/smpl_wrapper.py"
        # 読み込まれるだけで、値は使われないか、重みで上書きされる2つ。空の値を置く
        " && mkdir hmr4d/utils/body_model && python -c \"import numpy as np, torch;"
        " torch.save({}, 'hmr4d/utils/body_model/coco_aug_dict.pth');"
        " np.savez('hmr4d/network/hmr2/configs/smpl_mean_params.npz', pose=np.zeros(144), shape=np.zeros(10), cam=np.zeros(3))\""
        # 人を探す YOLO と、カメラの動きを追う部品を読み込ませない。どちらも使わない
        " && : > hmr4d/utils/preproc/__init__.py"
        f" && pip install --no-deps -e . && mkdir -p inputs && ln -s {ASSETS}/checkpoints inputs/checkpoints",
    )
    # レンズの計算と骨のつながり（core/）を、起動のたびに手元から載せる。ここを変えても、イメージは作り直されない
    .add_local_python_source("core")
)

app = modal.App("gvhmr-reconstruct")
vol = modal.Volume.from_name("gvhmr-assets", create_if_missing=True)

# HuggingFace ミラー（Google Drive の公式配布は、回数の制限で落ちることがある）
HF_REPO = "ryanrudes/gvhmr"
HF_FILES = [
    "gvhmr/gvhmr_siga24_release.ckpt",
    "hmr2/epoch=10-step=25000.ckpt",
    "vitpose/vitpose-h-multi-coco.pth",
]


@app.function(image=image, volumes={ASSETS: vol}, timeout=1800)
def fetch_checkpoints():
    """3つの重みを Volume に取得する（はじめに1回だけ）。"""
    from huggingface_hub import hf_hub_download

    for name in HF_FILES:
        print("✅", hf_hub_download(repo_id=HF_REPO, filename=name, local_dir=f"{ASSETS}/checkpoints"))
    vol.commit()


def _model(skeleton: list):
    """GVHMR を組み立てて、重みを読む。人体モデルを読む部品だけ、本人の骨格に差し替える。"""
    import sys
    import types

    import torch
    from omegaconf import OmegaConf

    from core.skeleton import PARENTS

    class Skeleton(torch.nn.Module):
        """人体モデルの代わり。GVHMR が聞くのは、骨のつながりと、基準の姿勢での関節の位置だけ。"""

        def __init__(self):
            super().__init__()
            self.register_buffer("parents", torch.tensor(PARENTS[:22]), persistent=False)
            self.register_buffer("rest", torch.zeros(22, 3), persistent=False)

        def get_skeleton(self, betas):
            return self.rest.expand(*betas.shape[:-1], -1, -1)

    sys.modules["hmr4d.utils.smplx_utils"] = types.SimpleNamespace(make_smplx=lambda kind: Skeleton())
    from hmr4d.model.gvhmr.pipeline.gvhmr_pipeline import Pipeline

    model = Pipeline(                                               # 設定は GVHMR の demo.yaml と同じ
        OmegaConf.create({"weights": None, "normalize_cam_angvel": True, "endecoder_opt": {
            "_target_": "hmr4d.model.gvhmr.utils.endecoder.EnDecoder", "stats_name": "MM_V1_AMASS_LOCAL_BEDLAM_CAM"}}),
        OmegaConf.create({"_target_": "hmr4d.network.gvhmr.relative_transformer.NetworkEncoderRoPE"}))
    weights = torch.load(f"{ASSETS}/checkpoints/{HF_FILES[0]}", map_location="cpu")["state_dict"]
    model.load_state_dict({k.removeprefix("pipeline."): v for k, v in weights.items()})
    # 1つの起動で何本も復元することがあるので、骨格は、組み立てたあとで1本ごとに入れる
    model.endecoder.smplx_model.rest = torch.tensor(skeleton, dtype=torch.float32)[:22]
    return model.eval().cuda()


@app.function(image=image, gpu="T4", volumes={ASSETS: vol}, timeout=900)
def reconstruct(video_bytes: bytes, name: str, boxes: list, lens_mm: float | None, skeleton: list) -> dict:
    """1本の動画から、関節の角度と体の位置を推測し、{"gv_pose.npz": 中身} を返す。中身は `core/body.py` の `place` に渡す。

    boxes は、復元する人を囲む枠 [左, 上, 右, 下] [px] をコマの順に並べたもの。lens_mm はレンズの焦点距離
    （35mm 判換算）で、None なら既定値。skeleton は本人の骨格（`core/body.py` の `fit`）。足を止める仕上げに使う。
    位置はカメラから見たもの（+Z が奥）。
    """
    import io
    import os
    import subprocess
    import time
    from pathlib import Path

    import numpy as np
    import torch

    from core.geometry import focal_px

    began = time.time()
    os.chdir(GVHMR)                                                 # GVHMR は重みを、ここから見た場所で探す
    # **回転の印を、絵に焼き込む。** iPhone の縦撮りは、横向きの絵に「90°回す」印が付いている。GVHMR は印を
    # 読まないので、そのままだと、倒れた人を推測して「それらしい間違った数字」を返す。
    # 劣化なし（-qp 0）で書く。ふつうに圧縮し直すと、割り当てられたマシンの CPU の数で絵がわずかに変わり、
    # 同じ動画なのに、関節が 3mm ほど（最大 2〜3cm）動くことがある
    src, video = "/tmp/video.mp4", "/tmp/upright.mp4"
    Path(src).write_bytes(video_bytes)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "ultrafast",
                    "-qp", "0", "-pix_fmt", "yuv420p", "-an", video], check=True)

    model = _model(skeleton)
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy, normalize_kp2d
    from hmr4d.utils.preproc.vitfeat_extractor import Extractor, get_batch
    from hmr4d.utils.preproc.vitpose import VitPoseExtractor
    from hmr4d.utils.video_io_utils import get_video_lwh

    n, width, height = get_video_lwh(video)
    box = get_bbx_xys_from_xyxy(torch.tensor([boxes[min(i, len(boxes) - 1)] for i in range(n)], dtype=torch.float32),
                                base_enlarge=1.2).float()
    images, cut = get_batch(video, box, img_ds=0.5)
    images = images.float()
    f = focal_px(width, height, lens_mm)
    clip = {"obs": normalize_kp2d(VitPoseExtractor().extract(images, cut), box), "bbx_xys": box,
            "f_imgseq": Extractor().extract_video_features(images, cut),
            "K_fullimg": torch.tensor([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]).expand(n, 3, 3),
            "cam_angvel": torch.tensor([1.0, 0, 0, 0, 1, 0]).expand(n, 6)}      # カメラは回っていない
    with torch.no_grad():
        out = model({"length": torch.tensor([n]).cuda(), **{k: v[None].cuda() for k, v in clip.items()}},
                    postproc=True, static_cam=True)["pred_smpl_params_incam"]
    turns, root = (v[0].float().cpu().numpy() for v in (torch.cat([out["global_orient"], out["body_pose"]], -1), out["transl"]))

    buf = io.BytesIO()
    np.savez_compressed(buf, turns=turns.reshape(n, 22, 3), root=root, rest=np.array(skeleton))
    seconds = time.time() - began
    print(f"{name}: {n}コマ {seconds:.0f}秒 ≒ ${seconds * 0.000164:.3f}（T4。起動の分は別）")
    return {"gv_pose.npz": buf.getvalue()}
