# Form Analyzer

スマホで撮った動画から身体の動きを**3Dで測り**、前回と比べ、
**「どこをどう直すか」を根拠付きで返す**ツール。

**現在の目標: レッスンで使える MVP。テニスから始め、次にゴルフのコーチへ広げる。**
撮る → 測る → 前回と比べる → 生徒に渡すレポートになる、までを作る。
方針・段階・優先順位の正本は **[issue 021](docs/issues/021-mvp-direction.md)**。

| 層 | 担当 |
|---|---|
| 測る | GVHMR と SAM 3D Body で復元し、良いところを組み合わせる。毎回同じ計算で数字が出る |
| 意味づけ | `domains/` の局面・指標・根拠表 |
| 説明 | LLM（`analysis/lesson_coach.py`）。測った数字と論文から、直すところと練習メニューを書く。測定と判定はさせない |

テニスから始まり、野球・オペラ・ゴルフに広げた。野球とオペラは残したまま凍結している。

---

## なぜ作り直しているか

初代MVPは MediaPipe の **2D姿勢推定**で作られていたが、目標に対して原理的な限界があった。

| やりたいこと | 2Dでの問題 |
|---|---|
| 重心・体重移動 | 奥行きが無いため**測定不可能**。2Dピクセルの加重平均は単位も床基準も無い物理的に無意味な値 |
| 関節角度 | カメラアングルで見かけの角度が歪む |
| キネティックチェーン | 3次元の回転が取れず評価できない |
| 打点(ヒットポイント) | 旧実装のボール検出はモック（偽データ） |
| プロ比較 | 時間同期・体格正規化なしのフレーム単位差分は、同じ局面を比べていない |

→ **土台を world-grounded な3D人体復元に置き換える。**

旧2D実装は `legacy-2d` ブランチに保存してある（参照専用）。

---

## これまでに確かめたこと（テニス）

### ✅ P0: 技術検証クリア（2026-07-19）

自分のサーブ動画で GVHMR を実行し、3D重心が妥当かを検証した。

| 指標 | 結果 |
|---|---|
| 重心の高さ範囲 | 0.890 – 1.120 m（身長の約55%＝解剖学的に妥当） |
| 沈み込み（トロフィーポーズ） | frame 87 / 0.953 m |
| **打点（動画上の実際の接球と一致）** | **frame 103 / 1.120 m** |
| 伸び上がり | +0.167 m / **0.28 秒** |

**重心の最高点が実際の打点と一致した。**
動画のピクセルを見ずに、3D重心の波形だけからサーブの打点を特定できた。

> **2026-12-25 訂正**: 正しかったのは**時刻**だけで、**高さは小さく出ていた**。サーブ8本を映像と比べると、
> 腰が上がる量は映像の 45 cm に対して 19 cm だった。いまは SAM 3D Body と組み合わせて 36 cm
> （[issue 021](docs/issues/021-mvp-direction.md) の「復元の選び方」）。

→ 当時の Colab 手順は Modal へ移行後に削除（[issue 002](docs/issues/002-modal-gvhmr-backend.md)）。レシピは `backend/reconstruct.py` の image 定義に焼いてある。

### ✅ フィードバック生成

計測値から改善点を言葉で返す層を実装した（[analysis/](analysis/)）。

**「プロと違うから直せ」とは言わない。** プロ同士でもフォームは大きく異なり、差は必ずしも
欠点ではないし、体格が違えば真似できない。代わりに誰にでも当てはまる
力学的原理（キネティックチェーンの順序、打点タイミング）で判定する。
参照動画も権利処理も不要で、かつ最も価値の高い指摘が得られる。

提示は**一度に1〜2件まで**。人は複数の修正キューを同時に処理できず、
15件の指摘は0件と同じになる。

### ⚠️ 撮影要件: キネティックチェーンには 120fps 以上

実データで、システムが**1フレーム差を根拠に力の伝達順序の逆転を指摘した**。
30fps では1フレーム=33ms だが、連鎖の隣接体節の時間差は 20〜40ms しかなく、
**そもそも分解できない量について主張していた**。

現在は 60fps 未満では順序を判定せず、レポートにその旨を明示する。
評価したい場合は iPhone のスローモード等で 120/240fps 撮影のこと。

### ⚠️ 撮影要件: カメラは固定（三脚）

3D復元は**静止カメラ前提**で呼んでいる（GVHMR の `-s`）。カメラが動くと、その
動きが人物の動きとして世界座標に足し込まれる。実測でお手本用の放送クリップは
背景が毎秒6.3%流れており、その結果:

| | 影響 |
|---|---|
| 重心の伸び上がり・跳躍・水平移動 | **使えない**（世界座標の並進そのもの） |
| 打点タイミング | **使えない**（重心ピークとの差なので） |
| 膝・肘・体幹の角度 | 使える（`body_pose` 由来で影響を受けにくい） |
| 沈み込み・打点のフレーム | 使える（座標に依存しない） |

数値は計算できてしまうので、**もっともらしく間違った値**が出る。比較ビューアは
該当する指標を「— 使えません」と表示し、値を出さない。

投げる前に確認する:

```bash
python tools/camera_motion.py X.mp4        # 静止なら 0.0%/秒 前後
```

**お手本の素材も三脚固定で撮ったものに統一する方針**（2026-08-09 決定）。
カメラ運動に対応する道（SLAM）は [issue 008](docs/issues/008-moving-camera-slam.md)
に残してあるが、素材側を揃えれば不要になる。

### 次の課題

[issue 021](docs/issues/021-mvp-direction.md) の段階表を参照。

---

## リポジトリ構成

```
REDESIGN.md    設計方針・技術選定・ロードマップ
backend/       3D復元を Modal のサーバーレスGPUで実行。両方を動かして core/combine.py で1つにする
  reconstruct.py       GVHMR — 奥行きと、動きの滑らかさ
  reconstruct_sam3d.py SAM 3D Body + MHR — 画面の上の位置と、体の表面
videos/        元動画の置き場（中身は git に入らない）。解析前の確認手順はここの README
core/          競技に依存しない計測（純numpy / GPU不要）
  skeleton.py    SMPL 24関節の定義・体節質量比
  geometry.py    幾何ユーティリティ
  kinematics.py  重心・床・関節角・捻転・手の向き・連鎖
  anchor.py      映像で止まっている足を、3Dでも止める（表示用）
  surface.py     体の表面（ポリゴン）を、床の上に置いて見せる（表示用）
  convert.py     他の骨格 → SMPL24（SAM 3D Body の MHR）
  combine.py     GVHMR と SAM 3D Body を1つの24関節にする
domains/       競技ごとの局面・指標・判定
  base.py           ドメインの型。Tier A/B/C と連鎖の判定（全競技共通）
  tennis_serve.py   テニス サーブ — 実装済み
  tennis_stroke.py  テニス フォア・バック — 指標のみ。打点は打球音で決める
  golf_swing.py     ゴルフ       — 指標のみ（判定は出典待ち）
  baseball_pitch.py 野球 投球    — 指標のみ。実映像で局面検出を確認済み（連鎖判定は240fps以上）
  baseball_swing.py 野球 打撃    — 指標のみ。接地・インパクト（手の最速で代用）
  opera_posture.py  オペラ 姿勢  — 指標のみ。声は core/audio.py
  *_evidence.py     根拠表（テニスのフォア・ゴルフ・オペラ）。LLM に渡す唯一の文献
analysis/      アプリ層。core と domains をつなぐ薄い層 + CLI
  progress.py     前回との比較
  lesson_coach.py レッスンのAIレポート（まとめ・直すところ・練習メニュー）
  coach.py        1本の解析に付ける改善点（ゴルフ・オペラ）
web/           ブラウザで見る（配信は web/devserver.py）
  clip.html      1本を見る — 元動画と3D骨格を同期表示。競技を問わない。人に見せる画面
  index.html     単体解析 — 動画を投げて結果を見る（GVHMR の Web API）
  compare.html   お手本と横に並べる — 映像・3D・数字・AIレポート。描き込みもできる
  report.html    生徒に渡すレポート — AIのまとめと練習メニュー、前回との比較。印刷できる
  session.html   多数本   — 1回の練習をまとめて見る（ばらつき・時系列）
  skeleton.js    3D骨格の表示。compare/clip/session が共有
  surface.js     体の表面（ポリゴン）の表示
  drawing.js     描き込み
  coach.js       AIレポートの表示。compare/report が共有
  avatar.js      VRMへのリターゲット
tests/         合成サーブデータによる検証
tools/         補助スクリプト
  videoinfo.py     動画の実fps（コンテナ上の再生レート）を読む
  estimate_fps.py  空中の重心の落ち方から実fpsを推定（スロー動画用）
  camera_motion.py カメラが動いていないか（動くと世界座標が壊れる）
  find_strokes.py  ラリーの動画から1人の打球を見つけ、1本ずつ切り出す（Mac 専用。pose2d.swift を使う）
  find_serves.py   長い動画からサーブ区間を見つけ、1本ずつ切り出す
  make_clip.py     clip.html 用のデータ生成（元動画も縮小して同梱）
  compare_lesson.py レッスンの打球とお手本を並べるデータ生成（compare.html）
  unslow.py        同じ絵を並べて遅くしたスロー動画を、撮ったときの速さに戻す
  make_compare.py  サーブ2本を並べるデータ生成（compare.html。GVHMR の復元を使う）
  make_session.py  多数本をまとめて集計（ばらつき・結果との関係）
  golf_step_report.py ゴルフの復元結果を、変更の前後で同じ物差しで並べる
  lesson.py        レッスンの記録と、前回との比較レポート（report.html）
  coach.py         測った数字と根拠表から、LLM に文章を書かせる（AIレポート）
```

GVHMR が非商用だった間に代替を3つ評価し、GEM-X・TRAM は撤去した。**いまは GVHMR と SAM 3D Body を
両方動かし、組み合わせて使う**（2026-12-25。[issue 021](docs/issues/021-mvp-direction.md) の「復元の選び方」）。
片方だけでも動く。いまは無料の試用の段階で、有料にするときにやることも同じ issue にまとめてある。

3D復元は GPU が要るため Modal 上で実行して**24関節**を返し、その関節から
`core/` が重心・角度を、`domains/` が局面と判定を導出する、という分業。
重心も上軸も関節の純関数なので、GPU側は関節までを担い、以降はローカルで動く。

**1リポジトリで複数の競技**を扱う。共有するのは `core/`（計測）と
保存・比較・表示で、競技ごとに違うのは局面・指標・判定だけ
（[issue 011](docs/issues/011-commercial-architecture.md)）。

```bash
uv venv && uv pip install -e ".[dev]"
pytest

# 動画の実fpsを確認（時間の指標はすべてこの値に依存する）
python tools/videoinfo.py temp_my_serve.mp4

# テニスのレッスン（ストローク）: 切り出し → 復元と記録 → 前回との比較。撮り方とサーブの手順は --help
python tools/find_strokes.py rally.MOV --view side --hand right --out clips/0110
python tools/lesson.py add --student s01 --clips clips/0110 --focus shoulder_turn_deg
python tools/lesson.py report --student s01

# お手本と横に並べる（スロー動画なら、先に tools/unslow.py）。--ref-contact は、お手本の打点の時刻（秒）
python tools/compare_lesson.py --lesson s01/2027-01-10/tennis_forehand-side --clips clips/0110 \
    --ref output_ref/forehand.mp4 --ref-label お手本 --ref-contact 1.30 --name forehand

# AIレポートを付ける（並べたページと、生徒に渡すレポートの両方）。はじめに1回だけ、サインインする
uv pip install -e ".[coach]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python tools/coach.py --compare forehand --about "初級者"
python tools/lesson.py report --student s01

# 3D復元（Modal GPU）→ 解析。詳細は backend/README.md
modal run backend/reconstruct_sam3d.py --video videos/baseball/x.mp4 --out output_x
python -m analysis --joints output_x/s3_joints.npy --fps 24 --domain baseball_pitch

# 人に見せる（元動画＋3D骨格＋計測値）
python tools/make_clip.py --joints output_x/s3_joints.npy --fps 24 \
    --domain baseball_pitch --video videos/baseball/x.mp4 --label "投球フォーム解析"
python web/devserver.py   # → http://127.0.0.1:8123/clip.html

# 競技を指定する（既定はテニスのサーブ）
python -m analysis --list
python -m analysis --joints out/joints.npy --fps 60 --domain golf_swing
```

## 実行環境について

3Dモデルの推論には **NVIDIA GPU が必要**（Apple Silicon では動かない）。
**Modal のサーバーレスGPU（T4）**で実行する。`modal run` の1コマンドで、
環境の再構築なしにクラウドGPUで復元し、結果をローカルへ返す。

- 計算コスト: ストローク（約110コマ）は1本 約 $0.07、サーブ（約200コマ）は1本 約 $0.10。2つの復元を合わせた実費
- 待ち時間: ストローク6本を同時に流して約5分（2026-12-25 実測）

セットアップ手順は [backend/README.md](backend/README.md) を参照。

---

## 参考（2024–2026）

- **GVHMR**: World-Grounded Human Motion Recovery via Gravity-View Coordinates (SIGGRAPH Asia 2024 / TPAMI 2026)
- **WHAM**: Reconstructing World-Grounded Humans with Accurate 3D Motion (CVPR 2024)
- **TRAM**: Global Trajectory and Motion of 3D Humans from In-the-Wild Videos (ECCV 2024)
- **OpenCap**: 低コスト・マーカーレス動作解析（妥当性検証論文多数）
