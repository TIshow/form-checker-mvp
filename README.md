# Form Analyzer

スマホで撮った動画から身体の動きを**3Dで測り**、前回と比べ、
**「どこをどう直すか」を根拠付きで返す**ツール。

**現在の目標: レッスンや練習で使える MVP。テニスから始め、野球の投球も同じ画面で使えるようにした。**
撮る → 測る → 前回と比べる → 生徒に渡すレポートになる、までを作る。
方針・段階・優先順位の正本は **[issue 021](docs/issues/021-mvp-direction.md)**。

| 層 | 担当 |
|---|---|
| 測る | GVHMR と SAM 3D Body で復元し、良いところを組み合わせる。毎回同じ計算で数字が出る |
| 意味づけ | `domains/` の局面・指標・根拠表 |
| 説明 | LLM（`analysis/lesson_coach.py`）。測った数字と論文から、直すところと練習メニューを書く。測定と判定はさせない |

画面から最後まで出せるのは、テニスのフォア・バック・サーブと、野球の投球。ゴルフ・野球の打撃・オペラは、コマンドで
数字のレポートまで。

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

→ **土台を3D人体復元に置き換える。**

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

3D復元は、**止まったカメラ**で撮った動画を前提にしている。カメラが動くと、その動きが人の動きに足し込まれる。
背景が毎秒6.3%流れる放送の映像を、そのまま使ったとき（GVHMR だけで復元していたころの実測）:

| | 影響 |
|---|---|
| 重心の伸び上がり・跳躍・水平移動 | **使えない**（人とカメラの、どちらが動いたのか分からない） |
| 打点タイミング | **使えない**（重心の頂点との差なので） |
| 膝・肘・体幹の角度 | 使える（影響を受けにくい） |

数値は計算できてしまうので、**もっともらしく間違った値**が出る。

投げる前に確認する:

```bash
python tools/camera_motion.py X.mp4        # 静止なら 0.0%/秒 前後
```

レッスンの動画は、三脚で固定して撮る。**お手本の動画だけは、カメラが向きを変えて選手を追っていても使える。**
先に `tools/reference.py` で動きを止める（下の「お手本を用意する」。[issue 025](docs/issues/025-serve-and-reference.md)）。
カメラごと移動しながら撮った動画には使えない（[issue 008](docs/issues/008-moving-camera-slam.md)）。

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
  body.py        本人の骨格を作り、GVHMR の角度を24関節の位置に直す
  combine.py     GVHMR と SAM 3D Body を1つの24関節にする
  convert.py     他の骨格 → SMPL24（SAM 3D Body の MHR）
  filter.py      動きをならす
  surface.py     体の表面（ポリゴン）を、床の上に置く（表示用）
  feet.py        映像で止まっている足を、3Dでも止める（表示用）
  audio.py       声の大きさ・響き（オペラ）
  plot.py        重心の高さのグラフ
domains/       競技ごとの局面・指標・判定
  sports.py         画面で選べるスポーツの表。動画から何を見つけ、どの競技として記録するか
  base.py           ドメインの型。Tier A/B/C と連鎖の判定（全競技共通）
  tennis_serve.py   テニス サーブ — 指標と判定。打点は打球音で決める
  tennis_stroke.py  テニス フォア・バック — 指標のみ。打点は打球音で決める
  golf_swing.py     ゴルフ       — 指標のみ（判定は出典待ち）
  baseball_pitch.py 野球 投球    — 指標のみ。リリースは、手首がいちばん速い瞬間で決める
  baseball_swing.py 野球 打撃    — 指標のみ。接地・インパクト（手の最速で代用）
  opera_posture.py  オペラ 姿勢  — 指標のみ。声は core/audio.py
  *_evidence.py     根拠表（テニスのフォアとサーブ・野球の投球・ゴルフ・オペラ）。LLM に渡す唯一の文献
analysis/      数字を意味にする。1本の解析（python -m analysis）、前回との比較、AIの文章
  progress.py     前回との比較
  stats.py        2つの群の差が、偶然で説明できるかの検定
  lesson_coach.py レッスンのAIレポート（まとめ・直すところ・練習メニュー）
pipeline/      動画から、記録・レポート・ページのデータまでの流れ
  strokes.py        長い動画から、1人の打球や投球を見つけて切り出す（Mac 専用）
  serves.py         長い動画から、サーブを見つけて切り出す
  people.py         映像の中の人の姿勢と枠（Mac の Vision。pose2d.swift）
  reconstruction.py 2つの復元をクラウドで動かし、組み合わせて保存する
  records.py        レッスンの記録（lessons/）
  report.py         生徒に渡すレポートのデータ
  side_by_side.py   横に並べて見比べるページのデータ
  reference.py      お手本の動画の、スローとカメラの動きを直す
  camera.py         カメラが動いていないかを調べる
  video.py          動画の情報を読む・切る・縮める
  uploads.py        アップロードの画面の裏側。上の流れを、画面から順に動かす
  files.py          データの置き場所と、JSON の書き方
tools/         コマンド。引数を読んで pipeline/ などを呼ぶ。互いには読み込まない
  find_strokes.py   長い動画から1人の打球や投球を見つけ、1本ずつ切り出す
  find_serves.py    長い動画からサーブを見つけ、1本ずつ切り出す
  lesson.py         レッスンの記録（復元もここから）と、前回との比較レポート（report.html）
  compare_lesson.py レッスンの1本を、お手本や本人のほかの1本と横に並べる（compare.html）
  coach.py          測った数字と根拠表から、LLM に文章を書かせる（AIレポート）
  reference.py      お手本の動画を、並べる前に直す（スローを元の速さに戻し、カメラの動きを止める）
  camera_motion.py  カメラが動いていないか（動くと、人の動きに足し込まれる）
  videoinfo.py      動画の fps（ファイルに書いてある再生の速さ）を読む
web/           ブラウザで見る（配信は web/devserver.py）。詳細は web/README.md
  index.html     一覧 — いま開けるページ
  upload.html    動画を解析する — 動画を入れ、本人の打球や投球を選ぶと、比べるページとレポートができる
  compare.html   横に並べて見比べる — 映像・3D・数字・AIレポート。描き込みもできる
  report.html    生徒に渡すレポート — AIのまとめと練習メニュー、前回との比較。印刷できる
tests/         合成した動きによる検証（pytest）
docs/          設計の理由（REDESIGN.md）と、作業ごとの記録（issues/）
```

次のフォルダは手元だけにあり、git に入らない。

```
videos/        元動画。解析前の確認手順は videos/README.md
uploads/       画面から入れた動画（1本につき1フォルダ）と、切り出した打球や投球
clips/         切り出した1本ごとの動画
lessons/       レッスンの記録（生徒の記号 / 日付 / 打ち方と撮る向き）。3D復元の結果もここ
output/        レッスン以外の復元の結果（1本につき1フォルダ）
web/data/      ページが読むデータ
```

貯まるのは、フォアやバック1本あたり約 12 MB、サーブ1本あたり約 25 MB（切り出した動画・3D・ページのデータの合計）。
サーブは、構えから入れるので長い（[issue 024](docs/issues/024-one-format.md)）。

動画からページまでの流れは `pipeline/` にあり、アップロードの画面も `tools/` のコマンドも、同じ関数を呼ぶだけ。

GVHMR が非商用だった間に代替を3つ評価し、GEM-X・TRAM は撤去した。**いまは GVHMR と SAM 3D Body を
両方動かし、組み合わせて使う**（2026-12-25。[issue 021](docs/issues/021-mvp-direction.md) の「復元の選び方」）。
SAM 3D Body だけでも動く（`--method sam3d`）。いまは無料の試用の段階で、有料にするときにやることも同じ issue に
まとめてある。

GPU が要る推定だけを Modal で動かし、手元で**24関節**にまとめる。その関節から `core/` が重心・角度を、
`domains/` が局面と判定を導出する、という分業。重心も上の向きも関節だけから決まるので、
ここから後ろは、復元の手法が替わっても変わらない。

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

1. **動画を入れる。** スポーツ（テニスか、野球の投球）・だれの動画か・撮った日・撮った向きを選ぶと、打球や投球を探す
   （1分の動画で30秒ほど。ここまでは Mac の中だけ）
2. **本人のものを選ぶ。** 見つかった打球や投球が、並んで動く。ほかの人のものを外し、お手本と、次回までのテーマを選ぶ
3. **待つ。** 打球6本なら約5分、サーブや投球は約6分。画面は閉じてよく、一覧の「途中の動画」から戻れる。Mac は開けておく

できるのは、映像と3Dを並べて見るページと、生徒に渡すレポート。同じ生徒の2回目からは、前回との比較が付く。
選び直すのは、あとからでもできる（3Dが済んでいれば数秒）。

- **撮り方**: スマホを固定して、1倍で、60fps。足まで入れる（`python tools/find_strokes.py --help`）
- **お手本**は、下のコマンドで一度並べたものが、画面でも選べるようになる
- 選んだ1本ずつは、3Dにするためにクラウド（Modal）へ送られる。撮る前に、本人の了解を取ること

**テニス**

- **向き**: フォアとバックは横か前から、サーブは横（胸が見える側）か後ろから
- フォア・バック・サーブは、自動で見分ける。スマッシュは、サーブと区別できないので、選ぶときに外す
- 打点を打球音で決めるので、音も要る

**野球の投球**（[issue 027](docs/issues/027-baseball-pitching.md)）

- **向き**: 横（胸が見える側）から。右投げなら三塁側、左投げなら一塁側。前足が着くところまで枠に入れる
- 出る数字: 歩幅、足上げの高さ、着地とリリースでの体の傾き、着地での肘の高さ、前の膝の曲がり
- スタンドなど遠くから望遠で撮ったものも使える。そのときは「細かい設定」で、レンズを「望遠・分からない」にする
- 音は使わない。腕がいちばん速く動いたところを探すので、投げる以外の速い動きも混ざる。選ぶときに外す
- **確かめたのは、まだ1人の1球（横から・24fps）だけ。** 前と後ろからは、実際の動画で確かめていない

### AIレポートの準備（はじめに1回だけ）

直すところと練習メニューを Claude に書かせるには、サインインが要る。済ませると、2 の画面に「AIレポート」の欄が出る。
無くても、ほかはすべて動く。論文の裏づけが付くのは、テニスのフォアハンドとサーブ、野球の投球。バックハンドには、まだ付かない。

```bash
uv pip install -e ".[coach]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

### 同じことを、コマンドで

画面とコマンドは同じ関数を呼ぶので、結果も記録も同じ。まとめて流したいときや、新しいお手本を足すときに使う。

```bash
# 1. 長い動画から、1本ずつ切り出す（Mac だけ）。一覧 clips/0110/sheet.jpg ができる。野球の投球なら --sport pitching を付ける
python tools/find_strokes.py rally.MOV --view side --hand right --out clips/0110

# 2. 3Dにして記録する。--drop は、一覧を見て外す番号。--focus は、次回に比べるテーマ（1つ）
python tools/lesson.py add --student s01 --clips clips/0110 --drop 3,7 --focus shoulder_turn_deg

# 3. お手本と横に並べる。--ref-contact は、お手本の打点の時刻（秒）。--ref から後ろを付けなければ、本人の打球どうしが並ぶ
python tools/compare_lesson.py --lesson s01/2027-01-10/tennis_forehand-side --name forehand \
    --ref output/ref/forehand.mp4 --ref-label お手本 --ref-contact 1.30

# 4. AIレポートを付ける（並べたページと、生徒に渡すレポートの両方）
python tools/coach.py --compare forehand --about "初級者"

# 5. 生徒に渡すレポートを作る
python tools/lesson.py report --student s01
```

音の無いサーブの動画は、1 の代わりに、動きだけで探して切り出す。打点は、手がいちばん高いところになる。

```bash
python tools/find_serves.py lesson.MOV --expect 10 --extract clips --sheet clips/sheet.png
python tools/lesson.py add --student s01 --view side --fps 60 --videos clips/serve_*.mp4
```

### お手本を用意する

止まったカメラで撮った、普通の速さの動画なら、そのまま 3 の `--ref` に渡せる。選手の映像はたいていスローで、
カメラも選手を追っているので、先に直す。終わりに、`--ref-contact` と `--ref-lens` に入れる値が出る。

```bash
# 同じ絵を何枚ずつか並べたスロー。自動で見分けて戻す。--contact は、元の動画での打点（秒）
python tools/reference.py slow.mp4 output/ref/forehand.mp4 --contact 5.2

# 高速撮影のスロー。撮ったときの1秒あたりの枚数を --shot に入れる。--start と --end で、使うところだけにする
python tools/reference.py serve.mp4 output/ref/serve.mp4 --shot 120 --start 2.87 --end 10.34 --contact 9.54
```

- **撮ったときの枚数は、動画を見ても書いていない。** まちがえると、お手本だけが速くなったり遅くなったりする。
  球が宙にある間は、どの映像でも落ち方が同じなので、そこから計算できる（[issue 025](docs/issues/025-serve-and-reference.md) に手順）
- **利き手は、本人と同じ選手を選ぶ。** 横からの映像は、反対側から撮ったものでもよい。3Dだけを、本人と同じ向きに回して並べる
- **数字は、1本だけの値。** その選手の平均でも、正解でもない
- **ほかの人の映像は、自分で見るためだけに使う。** 生徒に渡すレポートには入らない

## ほかの競技

ゴルフ・野球の打撃・オペラの画面は、まだ無い。1本ずつ切った動画をコマンドで記録すると、数字と姿勢の絵のレポート
（`report.html`）までは、同じ形で出る。

```bash
# ゴルフ（競技と撮る向きの一覧は python tools/lesson.py add --help）
python tools/lesson.py add --student s02 --domain golf_swing --view face_on --fps 60 \
    --videos a.mp4 b.mp4 c.mp4 d.mp4 e.mp4
python tools/lesson.py report --student s02
```

1本だけのときも同じ。`--videos` に1本だけ渡す。`--fps` には、撮ったときの1秒あたりの枚数を入れる
（時間の指標はすべてこの値で決まる。`python tools/videoinfo.py x.mp4` で確かめる）。

## 実行環境について

3Dモデルの推論には **NVIDIA GPU が必要**（Apple Silicon では動かない）。
**Modal のサーバーレスGPU**（GVHMR は T4、SAM 3D Body は L4）で実行する。1つのコマンドで、
環境の再構築なしにクラウドGPUで復元し、結果を手元へ返す。

- 計算コスト: ストローク（約110コマ）は1本 約 $0.05、サーブ（約200コマ）は1本 約 $0.09。2つの復元を合わせた実費
- 待ち時間: ストローク6本を同時に流して約5分、サーブは1本で約6分（2026-12-25 実測）

セットアップ手順は [backend/README.md](backend/README.md) を参照。

---

## 使っているモデルと、その許諾

| | 使うところ | 許諾 |
|---|---|---|
| [GVHMR](https://github.com/zju3dv/GVHMR) | 奥行きと、動きの滑らかさ | 作者の独自の許諾。用途の限定があり、商用と団体での利用は、使う前に登録が要る（無料） |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) | 画面の上の位置、体の大きさ | SAM License（商用可） |
| [MHR](https://github.com/facebookresearch/MHR) | 画面に出す体の表面 | Apache-2.0 |
| [SMPL-X Body](https://smpl-x.is.tue.mpg.de/bodylicense.html) | 骨格の基準（[core/body.py](core/body.py)） | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja) |

SMPL-X Body は courtesy of the Max Planck Institute for Intelligent Systems。平均の体から24関節の位置だけを取り、
左右を平均し、本人の手足の長さに合わせて変えている。**人体モデルの SMPL / SMPL-X そのものは使っていない**
（[issue 026](docs/issues/026-own-skeleton.md)）。経緯と、有料にするときに残っていることは
[issue 009](docs/issues/009-licensing-for-productization.md) と [021](docs/issues/021-mvp-direction.md)。

---

## 参考（2024–2026）

- **GVHMR**: World-Grounded Human Motion Recovery via Gravity-View Coordinates (SIGGRAPH Asia 2024 / TPAMI 2026)
- **WHAM**: Reconstructing World-Grounded Humans with Accurate 3D Motion (CVPR 2024)
- **TRAM**: Global Trajectory and Motion of 3D Humans from In-the-Wild Videos (ECCV 2024)
- **OpenCap**: 低コスト・マーカーレス動作解析（妥当性検証論文多数）
