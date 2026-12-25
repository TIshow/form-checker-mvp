# backend — 3D復元を Modal のサーバーレスGPUで動かす

2つの復元を**両方動かし、1つに組み合わせる**。app 名も Volume も分けてあるので互いに影響しない。

| ファイル | 手法 | 使うところ |
|---|---|---|
| `reconstruct.py` | **GVHMR** | 奥行き。前後のコマも見て推定するので、動きが滑らか |
| `reconstruct_sam3d.py` | **SAM 3D Body + MHR** | 画面の上の位置と、体の表面。1コマずつ推定するので、映像とよく合う |

## 組み合わせ方（2026-12-25）

```bash
python tools/lesson.py add --student s01 --clips clips/0110      # 両方を同時に動かし、組み合わせて記録する
```

`pipeline/reconstruction.py` が両方を呼び、[core/combine.py](../core/combine.py) が24関節1つ（`gs_joints.npy`）にする。
同じフォルダに、それぞれの結果（`gv_*`・`s3_*`）も残る。`--method gvhmr` か `--method sam3d` で片方だけにもできる。
なぜこの形にしたかと、測った差は [issue 021](../docs/issues/021-mvp-direction.md) の「復元の選び方」。
有料にするときに済ませることも、同じ issue にまとめてある。

2つを重ねるために、どちらにも同じものを渡す（`reconstruct(..., boxes=, lens_mm=)`）。

- `boxes`: 人の枠（コマごと）。Mac の Vision で作る（`pipeline/people.py` の `person_boxes`）。渡すと、
  どちらのファイルも人の検出を動かさない
- `lens_mm`: 35mm 判に直したレンズの長さ。**スマホの1倍は 24**。渡さないと約 43mm と見なし、人が実際より遠く、
  奥行きも引き伸ばされる。レンズの分からない映像（放送など）だけ、渡さない

GVHMR は重力を推定した世界座標（`gv_joints.npy`）と、カメラ座標（`gv_cam_joints.npy`）の両方を返す。
SAM 3D Body は**カメラ座標**だけを返すので、組み合わせた関節もカメラ座標になる。

### SAM 3D Body を動かす

```bash
modal run backend/reconstruct_sam3d.py::explore                 # 初回。API と重みの在処を確認
modal run backend/reconstruct_sam3d.py --video videos/baseball/x.mp4 --out output/x_s3
python -m analysis --joints output/x_s3/s3_joints.npy --fps 24 --domain baseball_pitch
```

- 重みは `gemx-assets` Volume にある。名前は GEM-X だが **SAM 3D Body の本体なので消さない**。初回は `::fetch_checkpoints`
- イメージ定義を変えると20分以上のビルドが走る
- 人物検出は同梱の vitdet（detectron2）ではなく GEM-X 側の YOLOX。ライセンスが軽く、イメージに既にある
- 配列で渡すフレームは **RGB**。cv2 の BGR をそのまま渡すと、エラーなしで精度だけ落ちる
- 出力は `s3_joints.npy`（SMPL24。骨盤・脊椎は導出）、`s3_mhr_keypoints.npy`（手を含む生の70点）、`s3_boxes.npy`（画像上の箱。左右の向きの検算用）、
  `s3_surface.npz`（体の表面。`core/surface.py` の `pack` で小さくしてから送る）、`s3_cam_t.npy`（その置き場所）
- **動画を切り詰めなくてよい。** 1フレームずつ独立に推定するので、GVHMR のような前後の立ち姿によるドリフトが無い

---

## GVHMR を Modal で動かす

3D復元 (GVHMR) を Modal 上で実行し、**24関節**（世界座標 `gv_joints.npy`、カメラ座標 `gv_cam_joints.npy`）と
レンダリング動画を返す。GPUを使うのはこの復元段だけで、重心・角度・フィードバックの
導出は後段の [analysis/](../analysis/)（純numpy、CPU/ローカル）の責務。
重心も上軸も関節の純関数なので、GPU側は関節までを担う。

計画と背景は [docs/issues/002](../docs/issues/002-modal-gvhmr-backend.md)。

## なぜ Modal か（Colab との違い）

Colab は毎セッション環境を作り直していた（Python 3.10 venv、chumpy の
`--no-build-isolation`、`from turtle import` バグ修正、5GBチェックポイントの再取得）。
Modal は**この環境をイメージに一度だけ焼き、二度と再構築しない**。
`reconstruct.py` の `image` 定義がその確定レシピそのもの。

## セットアップ（初回のみ）

```bash
# 依存
uv pip install --only-binary :all: modal   # cbor2 が Rust を要求するため wheel 強制
modal token new                             # GitHub連携アカウントで認証

# チェックポイントを Volume に取得（Modal上で実行、HuggingFace から）
modal run backend/reconstruct.py::fetch_checkpoints

# body models を Volume にアップロード（ライセンス制のためローカルから）
modal volume put gvhmr-assets \
    ~/Desktop/gvhmr_body_models/SMPL_NEUTRAL.pkl  /checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl
modal volume put gvhmr-assets \
    ~/Desktop/gvhmr_body_models/SMPLX_NEUTRAL.npz /checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz
```

## 実行

```bash
modal run backend/reconstruct.py --video videos/tennis/serve.mp4 --out output/serve
# → gv_joints.npy / gv_cam_joints.npy / レンダ動画 render_*.mp4 が output/serve に返る

python -m analysis --joints output/serve/gv_joints.npy --fps 60 --save output/serve
```

**レッスンの動画は `modal run` ではなく `tools/lesson.py add` で流す。** 1つの起動の中で全部を同時に処理し
（ストローク6本を、両方の手法で約5分）、済んだものは飛ばす。

結果のファイルは、手法ごとに名前の頭が違う（`gv_` = GVHMR、`s3_` = SAM 3D Body、`gs_` = 組み合わせ）。

### 投げる前の2つの確認

**1. 動作の部分だけ切り出す。** 立っているだけの区間が長いと、そこで復元が
ドリフトし、サーブ部分の結果まで巻き添えで壊れる。実例（10.9秒中サーブは末尾3秒）:

| | 全長を投げた | サーブだけ切り出した |
|---|---|---|
| 利き手の判定 | L（誤り） | R（正しい） |
| 沈み込み→打点 | 1 フレーム | 51 フレーム |
| 立位の足の高さ | 32.5cm 宙に浮く | 5.8cm |

```bash
modal run backend/reconstruct.py --video X.mp4 --start 4.8 --end 10.3
```

範囲は「動き出しの少し前 〜 フォロースルーまで」。切りすぎると助走が入らず、
1フレーム目からすでにトロフィー姿勢、ということが起きる。

**2. カメラが動いていないか調べる**（[issue 008](../docs/issues/008-moving-camera-slam.md)）。
`-s`（静止カメラ）で復元しているので、動く素材では跳躍や水平移動が信用できない。

```bash
python tools/camera_motion.py X.mp4 --start 4.8 --end 10.3
```

カット切り替わりらしき時刻も出るので、切り出し範囲を決める目安になる。お手本の動画で、カメラが選手を追って
向きを変えているだけなら、`tools/reference.py` で止めてから使える（[issue 025](../docs/issues/025-serve-and-reference.md)）。

## 構成

| 要素 | 役割 |
|---|---|
| `image` | GVHMR環境（Python 3.10 / torch 2.3+cu121 / chumpy / turtleバグ除去）。`core/` は起動のたびに手元のものを載せる |
| Volume `gvhmr-assets` | チェックポイント + body models。一度置けば毎回マウント |
| `fetch_checkpoints()` | HuggingFace `ryanrudes/gvhmr` から4つのckptを取得（初回のみ） |
| `reconstruct()` | 24関節（世界・カメラ）を返す。人の枠を渡さなければ `demo.py -s` を動かし、レンダ動画も返す |
| `main()` | ローカルの動画を送り結果を引き戻す `modal run` の入口 |

## 注意

- GPUは `T4`（P0で実績。14GB で足りた）。速くしたければ `gpu="L4"` に変更可
- 静止カメラ前提で `-s`（SLAM回避）。三脚固定の撮影が前提
- body models が Volume に無いと `reconstruct` は明確に失敗する（準備手順を実行）
- イメージに入っている GVHMR は 2026-05 の `6ec3ca3`。作り直すと最新版に変わるので、その前に
  [issue 021](../docs/issues/021-mvp-direction.md) の「有料にするときにやること」を読む
