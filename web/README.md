# web — ブラウザで見る画面

```bash
python web/devserver.py   # → http://127.0.0.1:8123/ に、いま開けるページの一覧が出る
```

| ページ | 見るもの | データを作るコマンド |
|---|---|---|
| `index.html` | 一覧。`web/data/` と `uploads/` にあるものから、開けるページを並べる | なし（`devserver.py` がその場で調べる） |
| `upload.html` | 動画を解析する。動画を入れ、本人の打球を選ぶと、下の2つができる（フォアとバック） | なし |
| `compare.html` | 横に並べて見比べる。お手本とも、本人の別の打球とも | `upload.html` の画面か、`tools/compare_lesson.py`、`tools/make_compare.py` |
| `report.html` | 生徒に渡すレポート | `upload.html` の画面か、`tools/lesson.py report` |
| `clip.html` | 1本を見る（競技を問わない） | `tools/make_clip.py` |
| `session.html` | たくさん打った日のまとめ | `tools/make_session.py` |

ページが共有する部品: `skeleton.js`（骨格）、`surface.js`（体の表面）、`drawing.js`（描き込み）、
`coach.js`（AIレポート）、`avatar.js`（アバター）。

データ（`web/data/`）とアバター（`web/avatar/`）は手元だけにあり、git に入らない。

`devserver.py` は `Cache-Control: no-store` を返す。標準の `http.server` だと
ブラウザが古いファイルを掴んだままになり、「直したのに変わらない」という誤解を生むため。

## `upload.html` — 動画を解析する（issue 023）

使い方は [README](../README.md) の「レッスンで使う」。画面は `upload.js`、時間のかかる仕事は `pipeline/uploads.py`、
その間の取り次ぎが `devserver.py`。入れた動画は1本ごとに `uploads/<番号>/` に入り、`job.json` に、いまどこまで
進んだかが書いてある。画面はそれを読んで描くだけなので、閉じても、開き直しても、続きから見られる。

| `state` | 画面 | 次にすること |
|---|---|---|
| `ready` | どんな動画か（だれ・いつ・どの向き・利き手） | `find` — 打球を見つける。Mac の中だけ |
| `found` | 本人の打球を選ぶ | `build` — 選んだ打球を3Dにして、ページとレポートを作る。クラウドを使う |
| `done` | できたページ | 選び直す（もう一度 `build`）、消す |

| 頼みごと | すること |
|---|---|
| `GET /api/options` | 選べる生徒・お手本・テーマ、AIレポートが使えるか |
| `POST /api/uploads` | 動画を入れる（本文が動画そのもの。名前は `X-Name`） |
| `GET /api/uploads/<番号>` | いまの状態と進み具合 |
| `POST /api/uploads/<番号>/find`・`build`・`stop` | 見つける・3Dにする・止める |
| `DELETE /api/uploads/<番号>` | 動画と、そこから記録した打球を消す |

開けるのは、この Mac の中からだけ（`127.0.0.1`）。ほかのサイトから操作されないように、`Host` と `Origin` も確かめる。

## `compare.html` — 横に並べて見比べる

`?set=<名前>` で `web/data/compare/<名前>/` を開く。付けなければ、GVHMR で復元したサーブの組
（`web/data/{mine,reference}.json`）を開く。操作は同じで、出せるものだけが違う。

| | レッスンの打球（`?set=forehand`） | サーブ（引数なし） |
|---|---|---|
| 作る道具 | `upload.html` の画面か、`tools/compare_lesson.py` | `tools/make_compare.py` |
| 復元 | GVHMR と SAM 3D Body の組み合わせ | GVHMR |
| 映像 | あり。3Dと同じ縮尺で並ぶ | なし |
| 3D | 体の表面と骨格 | 骨格とアバター |
| AIレポート | `coach.json` があれば出る | なし |

- **再生は局面で揃う。** 引いたところ・打点・振り終わりが同時に来るように、時間の長さを合わせる。
  撮影 fps や振る速さが違っても、同じ瞬間が並ぶ。「別々に動かす」で切れる
- **見る向きは連動する。** 片方を回すと、もう片方も同じ向きになる
- **右に並べるもの**は選べる。お手本か、本人のほかの打球。お手本なしで作ったページでは、本人の打球どうしが並ぶ
- **描き込み**は映像にも3Dにもできる。自由な線とまっすぐな線で、色を選べる。別の1本に切り替えても残る
- 映像と3Dは、床の下 15cm から頭上 2.25m までの同じ縮尺。体が枠から出るときは、3Dは体を追い、
  映像は動き全体が入るように枠を横へずらす
- お手本は1本だけの値なので、平均でも正解でもない。スロー動画は撮影時の fps が分からないので、
  時間と速さは並べない
- **お手本の映像は、自分で見るためのもの。** 生徒に渡すレポートには入れない

ページ本体は `compare.js`。作り方は、それぞれの道具の `--help` にある。

## `report.html` — 前回との比較レポート（issue 021）

コーチが生徒に渡すレポート。`?student=<生徒の記号>` で `web/data/lessons/<記号>/report.json` を読む。
作り方は `python tools/lesson.py --help`。外部のライブラリを使わないので、通信が弱い場所でも開ける。

AIレポートがあれば、「今日のまとめと練習」がいちばん上に出る（`tools/coach.py --lesson`）。印刷すると、
1枚目がまとめと練習、2枚目が姿勢と数字になる。無ければ、これまでどおり1枚。
記録をやり直して数字が変わると、前の文章は自動で外れる。お手本と比べた話は、このレポートには出ない。

`report.json` は `{"reports": [...]}` で、その日に記録した打ち方と撮る向きの組ごとに1つ入る。
2つ以上あると上にタブが出て、`&r=1` で2つ目が開く。印刷されるのは、開いているタブだけ。
前回と撮る向きが違って比べなかったときは、その理由を `note` に入れて上に出す。

姿勢の絵は**撮った向きだけ**を描く（別の角度は単眼では弱い奥行きの推定を見せることになる）。
向きは推測せず、復元の座標からそのまま取る。GVHMR も固定カメラなら水平の向きがカメラと揃う
（`analysis/progress.py` の `pose_images`）。向きの名前と、描く局面は各ドメインが持つ。

## `skeleton.js` — 3D骨格の表示（共有）

`compare.html`・`clip.html`・`session.html` が共有する。復元結果を見られる形に直す部分だけを
持ち、ページ固有のUI（再生・同期・アバター・描き込み）は各ページに置いてある。

`toDisplay()` が揃える3つが要点:

1. up軸を +Y に
2. **体の向きを揃える** — 揃えないと2本並べたとき片方が背中向きになる（実測187°差）
3. **足元を床に。基準は最低値ではなく中央値** — 最低値だと一度の沈み込みが床になり、
   さらに世界座標の原点の置き方は手法ごとに違う（GVHMR は床を y≈0 に置くが TRAM は置かない）

`createPane()` が `renderer.setSize(w, h, false)` を使うのも重要で、`true` だと
three がキャンバスに px 幅を書き込み、それがグリッド列を押し広げ、次のフレームで
さらに広がる増幅ループになる。表示サイズはCSSに任せる。

## `session.html` — 1回の練習をまとめて見る（issue #10）

多数本のサーブを集計する。**1本では原理的に分からないこと**が見える:

1. **ばらつき** — 中央値と範囲。あなたの典型値と振れ幅
2. **測定の安定度** — CV（変動係数）で指標どうしを比べる。実測42本では
   打点の高さ 1%（9cmの幅）に対し、跳躍は 42%。
   **CVの大きい指標は1本から語ってはいけない**
3. **入った / それ以外** — 中央値の差と、Holm 補正後の p
4. **時系列** — 打った順の推移。疲労で変わるか

```bash
python tools/make_session.py \
  --recon ~/.../recon --labels ~/.../clips/labels.csv \
  --fps 60
```

骨格は1本ずつ `web/data/serves/serve_NN.json` に分けてある。42本ぶんを1つに
まとめると40MB超になり、集計を見るだけでも全部読むことになるため。

**差が出なかったときの文言**をページに埋め込んである。「差が無いことの証明では
なく、この本数では言えない」という意味だと明示しないと、過剰に読まれるため。
差が出たときも「探索的な結果であり、直せば入るようになるとは言えない」と出る。

## アバター（`avatar.js`）

SMPL の**回転**を VRM に移す。位置ではなく回転を使うのは、体格が違っても成立するため。

肝は**レストポーズ差の吸収**で、VRM と SMPL は基準姿勢が約180°ヨーで食い違う。
これをボーンごとの最短回転に任せると軸が不定になりねじれるので、
先に体全体の向き `W` を揃えてから各ボーンの残差を補正する（補正角: 平均11.8°）。

VRM は `web/avatar/avatar.vrm` に置く（gitignore 済み。ライセンスは各自のモデルに従う）。
ラケットは**追跡していない飾り**で、前腕の延長方向に固定しているだけ。

## `clip.html` — 1本を見る（競技を問わない）

元動画と3D骨格を並べ、フレームを同期させる。局面のボタンで飛べる。
指標のラベルと向きの説明は各ドメインの `metric_labels` から来るので、
競技を足しても HTML は触らない。

```bash
python tools/make_clip.py --joints output/pitch_s3/s3_joints.npy --fps 24 \
    --domain baseball_pitch --video videos/baseball/x.mp4 --label "投球フォーム解析"
python web/devserver.py   # → http://127.0.0.1:8123/clip.html
```

測れなかった指標は **「測定できません」** と出る（NaN を 0 にしない）。

`--tripod` は、カメラを動かさずに撮った映像に付ける。映像で止まっている足が、3Dの表示でも、場所も
向きも止まる（計測値は変わらない）。

ストロークは、切り出した1本ごとに `--contact`（`strokes.json` の `contact_in_clip`）と `--view` を付ける。
付けないと、打点の印が数コマずれ、その向きでは当てにならない腕の数字も並ぶ。

```bash
python tools/make_clip.py --name stroke_fore --domain tennis_forehand --view behind --tripod --fps 30 --contact 1.23 \
    --joints lessons/s01/2026-12-24/recon/02_forehand-xxxx/s3_joints.npy --video clips/1224/02_forehand.mp4
# → http://127.0.0.1:8123/clip.html?clip=stroke_fore
```

複数のデモを並存させるときは `--name`。`web/data/<name>/` に出て、
`clip.html?clip=<name>` で開く。

**スロー映像**は撮影fpsと再生fpsが違う。指標は撮影fps（`--fps`）で、動画の
同期は再生fps（`--playback-fps`）で扱う。切り出して復元した関節なら
`--start` で元動画の開始秒を渡す。単一画像モデルの出力をスロー映像で使うときは
`--smooth-to-fps 30` 前後で平滑化しないと、ジッタが速度を埋め尽くす
（[core/filter.py](../core/filter.py)）。

```bash
python tools/make_clip.py --name batting --domain baseball_swing \
    --joints output/bat_s3/s3_joints_3-9s.npy --fps 240 --playback-fps 24 --start 3.0 \
    --smooth-to-fps 30 --video videos/baseball/batting_form.mp4 --label "バッティングフォーム解析"
# → http://127.0.0.1:8123/clip.html?clip=batting

python tools/make_clip.py --name opera --domain opera_posture \
    --joints output/opera_s3/s3_joints.npy --fps 30 --smooth-to-fps 10 \
    --video videos/opera/opera_form.mp4 --label "発声姿勢の解析" \
    --f0-range 300:1100        # 伴奏入りなので F0 は歌手の声域に絞る（issue 013）
# → http://127.0.0.1:8123/clip.html?clip=opera
# GVHMR だけの結果と並べる
python tools/make_clip.py --name opera_gvhmr --domain opera_posture --no-anchor \
    --joints output/opera/gv_joints.npy --fps 30 --smooth-to-fps 10 \
    --video videos/opera/opera_form.mp4 --label "発声姿勢の解析（GVHMR・確認用）" \
    --render "GVHMR メッシュ=output/opera/render_1_incam.mp4" --render "世界座標=output/opera/render_2_global.mp4"
# → http://127.0.0.1:8123/clip.html?clip=opera_gvhmr
# オペラは既定で音声（声量・SPR・F0）を同梱し、スクラブの下に帯で描く。--no-audio で外せる

# 手法が描いたレンダ動画（メッシュ重ね合わせ等）を同期表示するには --render
```

オペラは局面が無いので、局面ボタンは「開始 / 終了」だけになる。指標はすべて
区間の平均とばらつき。**ばらつき系（SD・揺れ）は単一画像モデルのジッタを含む**ので、
GVHMR より 1.5〜3倍大きく出る。人と比べるなら同じ手法どうしで。

視点の既定は、カメラ空間の復元（`gs_`・`s3_`）では撮影カメラの向きそのもの。
**GVHMR では「胸の側から撮った映像」を前提**に、体の向き（腰の左→右）から作っている。
背中側から撮った映像では「映像と同じ視点」ボタンは一致しない。計測値には影響しない。
GVHMR の座標もカメラと揃うと分かったので（上の `report.html` の節）、`s3_` と同じ方法に
置き換えられる。まだしていない。

カメラ空間の復元（`gs_`・`s3_`）では**接地足の固定が既定でオン**（`core/anchor.py`。`--tripod` を付けると `core/feet.py`）。
これが無いと体が床の上を滑って見える。`--no-anchor` で切れる。

見せる結果は、両方を組み合わせた `gs_joints.npy` で作る（`tools/lesson.py` が作る。
[backend/README.md](../backend/README.md)）。

## 改善点（生成AI・根拠付き）を付ける

```bash
python tools/coach.py --clip golf_gvhmr   # → web/data/golf_gvhmr/coach.json（サインインの手順は README）
```

`clip.html` は同じフォルダに `coach.json` があれば「改善点」のカードを出す。
根拠表と規律は `domains/<domain>_evidence.py` と issue 020。
