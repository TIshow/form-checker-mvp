"""GVHMR を Modal のサーバーレスGPUで動かす（issue #2）。

Colab で確定した環境レシピをそのまま Modal Image に焼き、毎回の環境再構築を無くす。
GPUを使うのは3D復元のみで、24関節を返す。重心・角度・フィードバックの導出は
analysis 側（純numpy）の責務。

ふだんは `tools/lesson.py` が呼ぶ（SAM 3D Body と組み合わせる。`pipeline/reconstruction.py`）。
このファイルだけを動かすのは、GVHMR の結果だけを見たいとき。

## 準備（初回のみ）

  # 1. チェックポイントを Volume に取得（HuggingFace から、Modal上で実行）
  modal run backend/reconstruct.py::fetch_checkpoints

  # 2. body models を Volume にアップロード（ライセンス制のためローカルから）
  modal volume put gvhmr-assets \
      ~/Desktop/gvhmr_body_models/SMPL_NEUTRAL.pkl  /checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl
  modal volume put gvhmr-assets \
      ~/Desktop/gvhmr_body_models/SMPLX_NEUTRAL.npz /checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz

## 1本だけ復元する

  modal run backend/reconstruct.py --video videos/tennis/temp_my_serve.mp4 --out output/serve
  # → gv_joints.npy / gv_pose.npz / レンダ動画 render_*.mp4 が --out に返る
  #   gv_pose.npz = 関節の回転（アバターへのリターゲット用。issue #5）
  # → python -m analysis --joints output/serve/gv_joints.npy --fps 60 --save output/serve

## 投げる前に: 動作の部分だけ切り出す（--start / --end）

長いクリップに立っているだけの区間が続くと、そこで復元がドリフトし、
**サーブ部分の結果まで巻き添えで壊れる**。実例（10.9秒のうちサーブは末尾3秒）:

                        全長を投げた   サーブだけ切り出した
  利き手の判定           L（誤り）      R（正しい）
  沈み込み→打点          1 フレーム     51 フレーム
  立位の足の高さ         32.5 cm 宙に   5.8 cm

  modal run backend/reconstruct.py --video X.mp4 --start 4.8 --end 10.3

切る範囲は「動き出しの少し前 〜 フォロースルーまで」。切りすぎると今度は
助走が入らない（開始時点ですでにトロフィー姿勢、ということが起きる）。
カット切り替わりをまたがないこと。`tools/camera_motion.py` が切り替わりらしき
時刻を出すので目安になる。

## 投げる前に: カメラが動いていないか（issue #8）

demo.py は `-s`（静止カメラ）で呼んでいる。カメラが動く素材では、その動きが
人物の動きとして世界座標に足し込まれ、跳躍や水平移動が信用できなくなる。

  python tools/camera_motion.py X.mp4 --start 4.8 --end 10.3
"""

from __future__ import annotations

from pathlib import Path

import modal

GVHMR = "/root/GVHMR"
ASSETS = "/assets"  # Volume のマウント先。中に checkpoints/ を置く

# --------------------------------------------------------------------------
# Image — 動くことを確かめたレシピ（docs/issues/002）
#   Python 3.10 / torch 2.3.0+cu121 / chumpy は --no-build-isolation /
#   GVHMR の `from turtle import` バグを除去 / requirements.txt は無改変
# --------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "build-essential", "wget")
    .run_commands(
        f"git clone https://github.com/zju3dv/GVHMR {GVHMR}",
        # GVHMR のバグ: body_model.py の不要な `from turtle import forward`
        f"cd {GVHMR} && find . -name '*.py' -exec sed -i '/from turtle import/d' {{}} +",
        # torch を先に固定（GVHMR 想定の版）
        "pip install torch==2.3.0 torchvision==0.18.0 "
        "--index-url https://download.pytorch.org/whl/cu121",
        # chumpy は setup.py が pip を要求するため、ビルド分離を切って個別に
        "pip install -U pip setuptools wheel",
        f"cd {GVHMR} && pip install --no-build-isolation chumpy==0.70",
        # 残りの依存（chumpy は解決済みなのでスキップされる）と GVHMR 本体
        f"cd {GVHMR} && pip install -r requirements.txt",
        f"cd {GVHMR} && pip install -e .",
        "pip install huggingface_hub",
    )
    # レンズの計算（core.geometry）を、起動のたびに手元から載せる。ここを変えても、イメージは作り直されない
    .add_local_python_source("core")
)

app = modal.App("gvhmr-reconstruct")
vol = modal.Volume.from_name("gvhmr-assets", create_if_missing=True)

# HuggingFace ミラー（Colab で実績。Google Drive はクォータ制限で落ちる）
HF_REPO = "ryanrudes/gvhmr"
HF_FILES = [
    "gvhmr/gvhmr_siga24_release.ckpt",
    "hmr2/epoch=10-step=25000.ckpt",
    "vitpose/vitpose-h-multi-coco.pth",
    "yolo/yolov8x.pt",
]


@app.function(image=image, volumes={ASSETS: vol}, timeout=1800)
def fetch_checkpoints():
    """HuggingFace から4つのチェックポイントを Volume に取得（初回のみ）。"""
    import os
    from huggingface_hub import hf_hub_download

    dest = f"{ASSETS}/checkpoints"
    os.makedirs(dest, exist_ok=True)
    for rel in HF_FILES:
        p = hf_hub_download(repo_id=HF_REPO, filename=rel, local_dir=dest)
        print("✅", p)
    vol.commit()
    print("=== Volume の中身 ===")
    for root, _, files in os.walk(dest):
        for f in files:
            print(os.path.join(root, f))


def _probe_fps(path: str) -> float | None:
    """動画の実フレームレートを ffprobe で読む。

    fps を人が申告する設計だと、取り違えても誰も気づけない。実際 60fps の動画を
    30fps として解析し、時間の指標がすべて2倍ずれていた。動画から取れるものは
    動画から取る。

    注意: これはコンテナ上の再生フレームレート。スローモーションとして
    「引き伸ばして保存された」動画では、実際の撮影レートはこれより高い。
    その場合は呼び出し側で上書きする必要がある。
    """
    import json
    import subprocess

    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate,r_frame_rate",
             "-of", "json", path],
            capture_output=True, text=True, timeout=60, check=True).stdout
        st = json.loads(out)["streams"][0]
        for key in ("avg_frame_rate", "r_frame_rate"):
            num, _, den = st.get(key, "").partition("/")
            if num and den and float(den) != 0:
                fps = float(num) / float(den)
                if fps > 0:
                    return fps
    except Exception as e:
        print(f"[fps] 検出できず: {e}")
    return None


def _prepare(video_bytes: bytes, name: str, start: float | None, end: float | None) -> str:
    """重みを GVHMR の想定パスへつなぎ、動画を書き出す。動画のパスを返す。

    start/end を渡すとその区間だけを切り出してから復元する。動作の前後に
    長い静止区間があると、そこで復元がドリフトして利き手判定などを狂わせる。
    実例: 10.9秒のうちサーブは末尾3秒だけで、前半8秒の立ち姿のノイズが
    利き手を誤判定させた。GPU時間も減る。
    """
    import os
    import subprocess

    os.chdir(GVHMR)

    # Volume のチェックポイントを GVHMR の想定パスへ結びつける
    os.makedirs("inputs", exist_ok=True)
    link = "inputs/checkpoints"
    if not os.path.islink(link):
        if os.path.exists(link):
            subprocess.run(["rm", "-rf", link], check=True)
        os.symlink(f"{ASSETS}/checkpoints", link)

    # body models が Volume にあるか確認（無ければ明確に失敗させる）
    for req in ["body_models/smpl/SMPL_NEUTRAL.pkl",
                "body_models/smplx/SMPLX_NEUTRAL.npz"]:
        if not os.path.exists(f"{ASSETS}/checkpoints/{req}"):
            raise FileNotFoundError(
                f"{req} が Volume にありません。README の準備手順（modal volume put）を実行してください。")

    stem = Path(name).stem
    src = f"inputs/{stem}.mp4"
    with open(src, "wb") as f:
        f.write(video_bytes)

    # **回転フラグを焼き込む。** iPhone の縦撮りは横向きの画素＋ displaymatrix で
    # 保存されている。GVHMR の内部デコーダはフラグを読まず、90° 倒れた人物を
    # 推定して「それらしい間違った数字」を返した（利き手 L、膝 160°、足 −0.99m）。
    # 再エンコードでフラグを画素に反映する。フラグの無い動画でも無害。
    baked = f"inputs/{stem}_baked.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
                    "-pix_fmt", "yuv420p", "-an", baked], check=True)
    src = baked

    if start is not None or end is not None:
        trimmed = f"inputs/{stem}_trim.mp4"
        cmd = ["ffmpeg", "-y", "-i", src]
        if start is not None:
            cmd += ["-ss", str(start)]
        if end is not None:
            cmd += ["-to", str(end)]
        # 再エンコードする（コピーだとキーフレーム境界までしか切れない）
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-an", trimmed]
        subprocess.run(cmd, check=True, capture_output=True)
        src = trimmed
        print(f"[trim] {start}〜{end} 秒を切り出しました")
    return src


def _smpl24(params: dict):
    """GVHMR が返す体のパラメータ（名前に反して SMPL-X）を、本体と同じ経路で 24関節 (F,24,3) [m] にする。"""
    import torch
    from hmr4d.utils.smplx_utils import make_smplx

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_smplx("supermotion").to(dev)
    with torch.no_grad():
        out = model(**{k: v.to(dev) for k, v in params.items()})
    s2s = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").to(dev)
    verts = torch.stack([torch.matmul(s2s, v) for v in out.vertices])
    jreg = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt").to(dev)
    return torch.einsum("jv,fvc->fjc", jreg, verts).cpu().numpy()


def _demo(src: str) -> tuple[dict, dict]:
    """GVHMR 付属の demo.py をそのまま動かす。人は YOLOv8 で探し、レンズは既定値。(体のパラメータ, レンダ動画)"""
    import glob
    import os
    import subprocess

    import torch

    subprocess.run(["python", "tools/demo/demo.py", f"--video={src}", "-s"], check=True)
    # GVHMR は入力ファイル名で出力先を決める
    folder = f"outputs/demo/{Path(src).stem}"
    res = torch.load(f"{folder}/hmr4d_results.pt", map_location="cpu")

    # GVHMR がレンダリングした3D動画（入力動画のコピーは除く）
    renders = {}
    for mp4 in sorted(glob.glob(f"{folder}/*.mp4")):
        base = os.path.basename(mp4)
        if "input" not in base:
            renders[f"render_{base}"] = Path(mp4).read_bytes()
    return res, renders


def _with_boxes(src: str, boxes: list, lens_mm: float | None) -> dict:
    """人の枠とレンズを渡して復元し、体のパラメータを返す。demo.py と同じ手順を、枠だけ差し替えて踏む。

    **YOLOv8 を使わない。** 許諾が AGPL で、製品に入れるとコードの公開を求められる。demo.py は使わなくても
    読み込むので、空の入れ物を先に置いて、読み込ませない。
    """
    import importlib.util
    import sys
    import types

    import torch

    from core.geometry import focal_px

    sys.modules.setdefault("ultralytics", types.SimpleNamespace(YOLO=None))
    sys.path.insert(0, GVHMR)
    sys.argv = ["demo.py", f"--video={src}", "-s"]                  # モデルの設定は demo.py のものを使う
    spec = importlib.util.spec_from_file_location("gvhmr_demo", "tools/demo/demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    cfg = demo.parse_args_to_cfg()
    from hmr4d.utils.preproc.vitfeat_extractor import get_batch

    n, width, height = demo.get_video_lwh(src)
    xyxy = torch.tensor([boxes[min(i, len(boxes) - 1)] for i in range(n)], dtype=torch.float32)
    xys = demo.get_bbx_xys_from_xyxy(xyxy, base_enlarge=1.2).float()
    images, cut = get_batch(src, xys, img_ds=0.5)
    images = images.float()
    points = demo.VitPoseExtractor().extract(images, cut)
    features = demo.Extractor().extract_video_features(images, cut)

    f = focal_px(width, height, lens_mm)
    K = torch.tensor([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=torch.float32)
    model = demo.hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    still = torch.eye(3).repeat(n, 1, 1)                            # カメラは動いていない
    return demo.detach_to_cpu(model.eval().cuda().predict(
        {"length": torch.tensor(n), "bbx_xys": xys, "kp2d": points, "K_fullimg": K.repeat(n, 1, 1),
         "cam_angvel": demo.compute_cam_angvel(still), "f_imgseq": features}, static_cam=True))


@app.function(image=image, gpu="T4", volumes={ASSETS: vol}, timeout=900)
def reconstruct(video_bytes: bytes, name: str,
                start: float | None = None, end: float | None = None,
                boxes: list | None = None, lens_mm: float | None = None) -> dict:
    """1本の動画を復元し、{ファイル名: 中身} を返す。**カメラが止まっていること。**

    gv_joints.npy は世界座標（y が上）、gv_cam_joints.npy はカメラ座標（+Z が奥）の24関節 (F,24,3) [m]。

    boxes は、復元する人を囲む枠 [左, 上, 右, 下] [px] をコマの順に並べたもの。lens_mm はレンズの焦点距離
    （35mm 判換算）。どちらも `pipeline/reconstruction.py` が渡す。boxes があるときは、レンダ動画を作らない。
    """
    import io
    import time

    import numpy as np
    import torch

    def packed(save, *args, **kw) -> bytes:
        buf = io.BytesIO()
        save(buf, *args, **kw)
        return buf.getvalue()

    t_start = time.time()
    src = _prepare(video_bytes, name, start, end)
    video_fps = _probe_fps(src)
    print(f"[fps] 動画から検出: {video_fps}")
    res, renders = _demo(src) if boxes is None else (_with_boxes(src, boxes, lens_mm), {})
    joints, camera = (_smpl24(res[f"smpl_params_{k}"]) for k in ("global", "incam"))

    # 関節の「回転」も返す（アバターへのリターゲット用。issue #5）。
    # 位置は体格差で破綻するが、回転なら体型の違うキャラにも移せる。
    #   global_orient (F,3) 体全体の向き / body_pose (F,63)=21関節×3 / transl (F,3)
    pose = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
            for k, v in res["smpl_params_global"].items()}

    elapsed = time.time() - t_start
    # T4 は $0.000164/秒（modal.com/pricing）。コンテナ起動分は別途上乗せ。
    print(f"joints {joints.shape}  pose {{{', '.join(f'{k}:{tuple(v.shape)}' for k, v in pose.items())}}}")
    print(f"[TIMING] {elapsed:.1f}s ≒ ${elapsed * 0.000164:.4f} (T4, 起動分は別)")
    return {"gv_joints.npy": packed(np.save, joints), "gv_cam_joints.npy": packed(np.save, camera),
            "gv_pose.npz": packed(np.savez, **pose), "_fps": str(video_fps or ""), **renders}


@app.local_entrypoint()
def main(video: str, out: str = ".",
         start: float | None = None, end: float | None = None):
    """ローカルの動画を Modal で復元し、関節 .npy とレンダ動画をローカルへ保存する。"""
    video_path = Path(video)
    data = video_path.read_bytes()
    print(f"送信: {video_path} ({len(data) / 1e6:.1f} MB) → Modal GPU で復元中…")

    results = reconstruct.remote(data, video_path.name, start, end)

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detected = results.pop("_fps", "")
    for fname, content in results.items():
        (out_dir / fname).write_bytes(content)
        print(f"✅ {out_dir / fname} ({len(content) / 1e6:.1f} MB)")

    fps = f"{float(detected):.0f}" if detected else "<実fps>"
    if detected:
        print(f"\n[fps] 動画から検出: {float(detected):.2f}")
        print("      スローモーションとして保存された動画なら、実際の撮影レートは"
              "これより高い。その場合は手で指定すること。")
    print(f"→ 次: python -m analysis --joints {out_dir}/gv_joints.npy "
          f"--fps {fps} --save {out_dir}")
