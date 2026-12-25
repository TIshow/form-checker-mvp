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
backend/       3D復元を、クラウド（Modal）の GPU で動かす
  reconstruct.py       GVHMR — 奥行きと、動きの滑らかさ
  reconstruct_sam3d.py SAM 3D Body + MHR — 画面の上の位置と、体の表面
core/          競技に依存しない計測（純numpy / GPU不要）
  skeleton.py    SMPL 24関節の定義・体節質量比
  geometry.py    幾何ユーティリティ
  kinematics.py  重心・床・関節角・捻転・手の向き・連鎖
  combine.py     GVHMR と SAM 3D Body を1つの24関節にする
  convert.py     他の骨格 → SMPL24（SAM 3D Body の MHR）
  filter.py      動きをならす。カメラの傾きを直す
  surface.py     体の表面（ポリゴン）を、床の上に置く（表示用）
  feet.py        映像で止まっている足を、3Dでも止める（表示用）
  anchor.py      足の高さだけを頼りに、接地した足を止める（表示用）
  audio.py       声の大きさ・響き（オペラ）
  plot.py        重心の高さのグラフ
domains/       競技ごとの局面・指標・判定
  base.py           ドメインの型。Tier A/B/C と連鎖の判定（全競技共通）
  tennis_serve.py   テニス サーブ — 実装済み
  tennis_stroke.py  テニス フォア・バック — 指標のみ。打点は打球音で決める
  golf_swing.py     ゴルフ       — 指標のみ（判定は出典待ち）
  baseball_pitch.py 野球 投球    — 指標のみ。実映像で局面検出を確認済み（連鎖判定は240fps以上）
  baseball_swing.py 野球 打撃    — 指標のみ。接地・インパクト（手の最速で代用）
  opera_posture.py  オペラ 姿勢  — 指標のみ。声は core/audio.py
  *_evidence.py     根拠表（テニスのフォア・ゴルフ・オペラ）。LLM に渡す唯一の文献
analysis/      数字を意味にする。1本の解析（python -m analysis）、前回との比較、AIの文章
  progress.py     前回との比較
  stats.py        2つの群の差が、偶然で説明できるかの検定
  lesson_coach.py レッスンのAIレポート（まとめ・直すところ・練習メニュー）
  coach.py        1本の解析に付ける改善点（ゴルフ・オペラ）
pipeline/      動画から、記録・レポート・ページのデータまでの流れ
  strokes.py        ラリーの動画から、1人の打球を見つけて切り出す（Mac 専用）
  serves.py         長い動画から、サーブを見つけて切り出す
  people.py         映像の中の人の姿勢と枠（Mac の Vision。pose2d.swift）
  reconstruction.py 2つの復元をクラウドで動かし、組み合わせて保存する
  records.py        レッスンの記録（lessons/）
  report.py         生徒に渡すレポートのデータ
  side_by_side.py   お手本と横に並べるページのデータ
  camera.py         カメラが動いていないかを調べる
  video.py          動画の情報を読む・切る・縮める
  uploads.py        アップロードの画面の裏側。上の流れを、画面から順に動かす
  files.py          データの置き場所と、JSON の書き方
tools/         コマンド。引数を読んで pipeline/ などを呼ぶ。互いには読み込まない
  find_strokes.py   ラリーの動画から1人の打球を見つけ、1本ずつ切り出す
  find_serves.py    長い動画からサーブを見つけ、1本ずつ切り出す
  lesson.py         レッスンの記録（復元もここから）と、前回との比較レポート（report.html）
  compare_lesson.py レッスンの打球とお手本を横に並べる（compare.html）
  coach.py          測った数字と根拠表から、LLM に文章を書かせる（AIレポート）
  unslow.py         同じ絵を並べて遅くしたスロー動画を、撮ったときの速さに戻す
  make_clip.py      1本を見るページのデータ（clip.html）
  make_compare.py   サーブ2本を並べるデータ（compare.html。GVHMR だけの復元を使う）
  make_session.py   たくさん打った日のまとめ（session.html。ばらつき・結果との関係）
  camera_motion.py  カメラが動いていないか（動くと世界座標が壊れる）
  videoinfo.py      動画の実fps（コンテナ上の再生レート）を読む
  estimate_fps.py   空中の重心の落ち方から実fpsを推定（スロー動画用）
  golf_step_report.py ゴルフの復元結果を、変更の前後で同じ物差しで並べる
web/           ブラウザで見る（配信は web/devserver.py）。詳細は web/README.md
  index.html     一覧 — いま開けるページ
  upload.html    動画を解析する — 動画を入れ、本人の打球を選ぶと、比べるページとレポートができる
  compare.html   お手本と横に並べる — 映像・3D・数字・AIレポート。描き込みもできる
  report.html    生徒に渡すレポート — AIのまとめと練習メニュー、前回との比較。印刷できる
  clip.html      1本を見る — 元動画と3D骨格を同期表示。競技を問わない
  session.html   たくさん打った日のまとめ
tests/         合成した動きによる検証（pytest）
docs/          設計の理由（REDESIGN.md）と、作業ごとの記録（issues/）
```

次のフォルダは手元だけにあり、git に入らない。

```
videos/        元動画。解析前の確認手順は videos/README.md
uploads/       画面から入れた動画（1本につき1フォルダ）と、切り出した打球
clips/         切り出した1本ごとの動画
lessons/       レッスンの記録（生徒の記号 / 日付 / 打ち方と撮る向き）。3D復元の結果もここ
output/        レッスン以外の復元の結果（1本につき1フォルダ）
web/data/      ページが読むデータ
web/avatar/    アバターのモデル
```

動画からページまでの流れは `pipeline/` にあり、アップロードの画面も `tools/` のコマンドも、同じ関数を呼ぶだけ。

GVHMR が非商用だった間に代替を3つ評価し、GEM-X・TRAM は撤去した。**いまは GVHMR と SAM 3D Body を
両方動かし、組み合わせて使う**（2026-12-25。[issue 021](docs/issues/021-mvp-direction.md) の「復元の選び方」）。
片方だけでも動く。いまは無料の試用の段階で、有料にするときにやることも同じ issue にまとめてある。

3D復元は GPU が要るため Modal 上で実行して**24関節**を返し、その関節から
`core/` が重心・角度を、`domains/` が局面と判定を導出する、という分業。
重心も上軸も関節の純関数なので、GPU側は関節までを担い、以降はローカルで動く。

**1リポジトリで複数の競技**を扱う。共有するのは `core/`（計測）と
保存・比較・表示で、競技ごとに違うのは局面・指標・判定だけ
（[issue 011](docs/issues/011-commercial-architecture.md)）。

## 準備

```bash
uv venv && uv pip install -e ".[dev,video,cloud]"
modal setup   # はじめに1回だけ。3D復元を動かすクラウドにサインインする（重みの準備は backend/README.md）
pytest
```

## レッスンで使う

```bash
python web/devserver.py   # → http://127.0.0.1:8123/ を開いて「動画を解析する」
```

1. **動画を入れる。** だれの動画か・撮った日・撮った向きを選ぶと、打球を探す（1分の動画で30秒ほど。ここまでは Mac の中だけ）
2. **本人の打球を選ぶ。** 見つかった打球が、並んで動く。ほかの人の打球を外し、お手本と、次回までのテーマを選ぶ
3. **待つ。** 打球6本なら約5分。画面は閉じてよく、一覧の「途中の動画」から戻れる。Mac は開けておく

できるのは、映像と3Dを並べて見るページと、生徒に渡すレポート。同じ生徒の2回目からは、前回との比較が付く。
打球を選び直すのは、あとからでもできる（3Dが済んでいれば数秒）。

- **撮り方**: スマホを固定して、1倍で、60fps。足まで入れる。打点を打球音で決めるので、音も要る（`python tools/find_strokes.py --help`）
- **フォアとバックだけ。** サーブやほかの競技は、いまはコマンドで記録する（`python tools/lesson.py --help`）
- **お手本**は、下のコマンドで一度並べたものが、画面でも選べるようになる
- 選んだ打球は、3Dにするためにクラウド（Modal）へ送られる。撮る前に、本人の了解を取ること

### AIレポートの準備（はじめに1回だけ）

直すところと練習メニューを Claude に書かせるには、サインインが要る。済ませると、2 の画面に「AIレポート」の欄が出る。
無くても、ほかはすべて動く。論文の裏づけが付くのは、テニスではフォアハンドだけ。

```bash
uv pip install -e ".[coach]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

### 同じことを、コマンドで

画面とコマンドは同じ関数を呼ぶので、結果も記録も同じ。まとめて流したいときや、新しいお手本を足すときに使う。

```bash
# 1. ラリーの動画から、打球を1本ずつ切り出す（Mac だけ）。一覧 clips/0110/sheet.jpg ができる
python tools/find_strokes.py rally.MOV --view side --hand right --out clips/0110

# 2. 3Dにして記録する。--drop は、一覧を見て外す番号。--focus は、次回に比べるテーマ（1つ）
python tools/lesson.py add --student s01 --clips clips/0110 --drop 3,7 --focus shoulder_turn_deg

# 3. お手本と横に並べる（スロー動画なら、先に tools/unslow.py）。--ref-contact は、お手本の打点の時刻（秒）。
#    --ref から後ろを付けなければ、本人の打球どうしが並ぶ
python tools/compare_lesson.py --lesson s01/2027-01-10/tennis_forehand-side --name forehand \
    --ref output/ref/forehand.mp4 --ref-label お手本 --ref-contact 1.30

# 4. AIレポートを付ける（並べたページと、生徒に渡すレポートの両方）
python tools/coach.py --compare forehand --about "初級者"

# 5. 生徒に渡すレポートを作る
python tools/lesson.py report --student s01
```

## 1本だけ解析する（競技を問わない）

```bash
# 動画の実fpsを確認（時間の指標はすべてこの値に依存する）
python tools/videoinfo.py videos/baseball/x.mp4

# 3D復元（クラウドの GPU）→ 解析。競技の一覧は python -m analysis --list
modal run backend/reconstruct_sam3d.py --video videos/baseball/x.mp4 --out output/x_s3
python -m analysis --joints output/x_s3/s3_joints.npy --fps 24 --domain baseball_pitch

# 人に見せる（元動画＋3D骨格＋計測値）
python tools/make_clip.py --name x --joints output/x_s3/s3_joints.npy --fps 24 \
    --domain baseball_pitch --video videos/baseball/x.mp4 --label "投球フォーム解析"
```

## 実行環境について

3Dモデルの推論には **NVIDIA GPU が必要**（Apple Silicon では動かない）。
**Modal のサーバーレスGPU**（GVHMR は T4、SAM 3D Body は L4）で実行する。1つのコマンドで、
環境の再構築なしにクラウドGPUで復元し、結果を手元へ返す。

- 計算コスト: ストローク（約110コマ）は1本 約 $0.07、サーブ（約200コマ）は1本 約 $0.10。2つの復元を合わせた実費
- 待ち時間: ストローク6本を同時に流して約5分（2026-12-25 実測）

セットアップ手順は [backend/README.md](backend/README.md) を参照。

---

## 参考（2024–2026）

- **GVHMR**: World-Grounded Human Motion Recovery via Gravity-View Coordinates (SIGGRAPH Asia 2024 / TPAMI 2026)
- **WHAM**: Reconstructing World-Grounded Humans with Accurate 3D Motion (CVPR 2024)
- **TRAM**: Global Trajectory and Motion of 3D Humans from In-the-Wild Videos (ECCV 2024)
- **OpenCap**: 低コスト・マーカーレス動作解析（妥当性検証論文多数）
