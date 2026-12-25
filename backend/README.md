# backend — 3D復元を Modal のサーバーレスGPUで動かす

2つの復元を続けて動かし、手元で1つに組み合わせる。

| ファイル | 手法 | 使うところ |
|---|---|---|
| `reconstruct_sam3d.py` | **SAM 3D Body + MHR** | 画面の上の位置、体の大きさ、体の表面。1コマずつ推定するので、映像とよく合う |
| `reconstruct.py` | **GVHMR** | 奥行きと、動きの滑らかさ。前後のコマも見て推定する |

このフォルダのファイルを直接動かすのは、はじめに重みを取るときだけ。ふだんは `pipeline/reconstruction.py` が呼ぶ
（コマンドなら `tools/lesson.py add`、画面なら `web/upload.html`）。

## 流れ

1. **人の枠を作る**（手元の Mac。`pipeline/people.py` の `person_boxes`）。クラウドでは人を探さない
2. **SAM 3D Body**（クラウド）。関節と体の表面を返す
3. **GVHMR**（クラウド）。2 の表面をちょうど囲む枠と、2 から作った**本人の骨格**（[core/body.py](../core/body.py) の `fit`）を渡す。
   返すのは、関節の角度と体の位置
4. **組み合わせる**（手元）。角度を骨格に当てはめて24関節の位置にし（`core/body.py` の `place`）、2 と合わせる
   （[core/combine.py](../core/combine.py)）

どちらにも同じレンズの長さ（`lens_mm`。35mm 判換算）を渡す。**スマホの1倍は 24**。渡さないと約 43mm と見なし、人が実際より
遠く、奥行きも引き伸ばされる。レンズの分からない映像（放送など）だけ、渡さない。

なぜこの形にしたかと、測った差は [issue 021](../docs/issues/021-mvp-direction.md) の「復元の選び方」と
[issue 026](../docs/issues/026-own-skeleton.md)。

### 結果のファイル（動画1本につき1フォルダ）

位置はどれも、カメラから見た座標 [m]（+X が画面の右、+Y が下、+Z が奥）。

| ファイル | 中身 |
|---|---|
| `gs_joints.npy` | **組み合わせた24関節** (F, 24, 3)。ここから後ろは、これだけを見る |
| `gv_pose.npz` | GVHMR の角度・体の位置・本人の骨格。`place` に渡すと24関節になる |
| `s3_joints.npy` | SAM 3D Body の24関節。骨盤と背骨は、ほかの関節から出している |
| `s3_surface.npz`、`s3_cam_t.npy` | 体の表面（`core/surface.py` の `pack` で小さくしたもの）と、その置き場所 |
| `s3_mhr_keypoints.npy` | 手の指や顔も入った、元の70点（[issue 006](../docs/issues/006-racket-tracking.md) 用） |
| `s3_boxes.npy` | 使った人の枠。左右の向きが映像と合うかの検算用 |

## 人体モデル（SMPL / SMPL-X）を使わない

GVHMR の公式の手順は、角度を位置に直すところと、足を止める仕上げで、SMPL-X のモデルを読む。商用で使うには別の契約が
要るモデルなので、読むところを本人の骨格に差し替えた。**環境にも、手元にも、SMPL のファイルは要らない。**

- 使っているのは、平均の体の関節の位置（24点）だけ。作者が CC BY 4.0 で公開している「SMPL-X Body」に当たる部分で、
  出どころは `core/body.py` に書いてある。**この表示は消さないこと**
- GVHMR のリポジトリに入っている SMPL のファイルは、環境を作るときに消している。人を探す YOLOv8（AGPL）も入れていない
- 画面に出す体の表面は MHR（SAM 3D Body の人体モデル。Apache-2.0）

## はじめに1回だけ

```bash
uv pip install -e ".[cloud]"
modal setup                                                # クラウドにサインインする
modal run backend/reconstruct.py::fetch_checkpoints        # GVHMR の重み（約5GB）
modal run backend/reconstruct_sam3d.py::fetch_checkpoints  # SAM 3D Body の重み（約3GB）
```

次に動かしたとき、環境（イメージ）が1度だけ作られる。GVHMR は数分、SAM 3D Body は20分以上。

## 動画の条件

- **1本に、1回の動作だけ。** 立っているだけの時間が長いと、GVHMR は動作のほうの結果まで崩す。実例（10.9秒のうち、
  サーブは末尾の3秒）:

  | | 全長を渡した | サーブだけ切り出した |
  |---|---|---|
  | 利き手の判定 | L（誤り） | R（正しい） |
  | 沈み込み→打点 | 1 フレーム | 51 フレーム |

  範囲は、動き出しの少し前からフォロースルーまで。`tools/find_strokes.py` と `tools/find_serves.py` は、この長さで切り出す
- **カメラは固定。** 動いているかは `python tools/camera_motion.py X.mp4` で確かめる。お手本の動画で、カメラが選手を追って
  向きを変えているだけなら、`tools/reference.py` で止めてから使える（[issue 025](../docs/issues/025-serve-and-reference.md)）

## 直すときに気をつけること

- **`reconstruct_sam3d.py` の `image` の定義は、1文字でも変えると20分以上の作り直しになる。** 関数の中と `core/` は、
  変えても作り直しにならない
- **`GEM-X` という名前のものを消さない。** GEM-X は使っていないが、SAM 3D Body の本体（リポジトリと、Volume `gemx-assets` の
  重み）がその中にある
- **GVHMR の版は固定してある**（`reconstruct.py` の `COMMIT`。2026-12-14 の版）。上げるときは、作者が変えたところと
  LICENSE を読み、記録の打球をもう一度復元して、数字が変わらないことを確かめる
- 動画は、劣化なしで書き直してから読ませる。ふつうに圧縮し直すと、割り当てられたマシンの CPU の数で絵がわずかに変わり、
  同じ動画なのに、関節が 3mm ほど（最大 2〜3cm）動くことがあった
- 関節の並び（`core/convert.py`）は、起動のたびに MHR の名前と照合し、食い違えば止まる
- 絵は **RGB** で渡す。cv2 の BGR をそのまま渡すと、エラーなしで精度だけ落ちる
