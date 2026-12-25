# Issue 022: コードの整理 — 動画からページまでの流れを1か所に集め、使わないものを外す

Status: Done（2026-12-25）
Created: 2026-12-25
関連: 方針は [021](021-mvp-direction.md) / 撤去した試作の画面は [003](003-web-app.md)

---

## なぜやったか

比較ページとAIレポートまで一通り動いた時点で、大事な処理がコマンド（`tools/`）の中に散らばり、
コマンドどうしが互いに読み込み合っていた。このままだと、アップロードの画面を作るときに
コマンドを呼び出すしかなくなる。

**計算の中身は変えていない。** 変えたのは置き場所と、使わないものの有無だけ（例外は下の「直した不具合」）。

## いまの決まり

- **`pipeline/`** … 動画から、記録・レポート・ページのデータまでの流れ。アップロードの画面も、ここの関数を呼ぶ
- **`tools/`** … 引数を読んで `pipeline/` などを呼ぶだけ。**`tools/` どうしは読み込み合わない**
- **`core/` `domains/` `analysis/`** … 動画や記録のファイルに触らない計算。numpy だけで動く
- **`backend/`** … クラウドで動く部分。クラウドへは `core/` だけを載せる
- 手元だけのデータは `videos/` `clips/` `lessons/` `output/` `web/data/` の5つ（どれも git に入らない）。
  同じ日に、画面から入れた動画の `uploads/` が加わった（[023](023-upload-screen.md)）

## 移したもの

| 前 | 後 |
|---|---|
| `tools/find_strokes.py` の中身 | `pipeline/strokes.py`（打球を見つける）、`pipeline/people.py`（人の姿勢と枠） |
| `tools/find_serves.py` の中身 | `pipeline/serves.py` |
| `tools/lesson.py` の中身 | `pipeline/reconstruction.py`（復元）、`records.py`（記録）、`report.py`（レポート） |
| `tools/compare_lesson.py` の中身 | `pipeline/side_by_side.py` |
| `tools/camera_motion.py` の中身 | `pipeline/camera.py` |
| 動画の読み書き、JSON の書き方（あちこちにあった） | `pipeline/video.py`、`pipeline/files.py` |
| `tools/pose2d.swift` | `pipeline/pose2d.swift` |
| `core/anchor.py` の、映像を頼りに足を止める部分 | `core/feet.py` |
| 群どうしの差の検定（2か所にあった） | `analysis/stats.py` |
| 投球と打撃の、前足の接地の探し方（2か所にあった） | `domains/baseball_pitch.py` の `foot_plant` |
| `tests/test_serve_analysis.py`（全競技が1ファイルに入っていた） | `test_tennis_serve.py`、`test_other_sports.py`、`test_core.py`、`test_stats.py`、`test_coach.py` |
| `REDESIGN.md` | `docs/REDESIGN.md` |
| `output/`（中身が直に入っていた）、`output_*`（11個） | `output/serve/`、`output/<名前>/` |

## 外したもの（git の履歴には残る）

- 試作のアップロード画面（サーブ1本・GVHMR だけ）と、そのためのクラウドの窓口。いまのレッスンの流れとは
  つながっていなかった。`web/index.html` は、**いま開けるページの一覧**になった
- 呼ばれていない関数と引数: `analyze_from_files`、`contact_mask`、`height_above_ground`、`P_REFERENCE`、`_top_frame`、
  `python -m analysis --anchor`

## 残したもの

- **野球・オペラ・ゴルフのコード**。凍結しているだけで、使える（[021](021-mvp-direction.md)。前の形のページは [024](024-one-format.md) で外した）
- `backend/reconstruct_sam3d.py` の、GEM-X という名前の付いた部分。SAM 3D Body を動かすのに要る
- `tools/golf_step_report.py`。GVHMR を最新版にするとき、前後を比べるのに使う（→ [024](024-one-format.md) で外した）
- クラウドの環境（イメージ）の定義。1文字でも変えると作り直しになり、GVHMR の版も変わる

## 直した不具合

- お手本の動画が横長だと、映像の枠が広がって、ほかの枠が小さくなっていた（`pipeline/side_by_side.py` の `windows`）
- 復元を2つ同時に起動すると、片方が「already in use」で落ちることがあった。原因はクラウドの窓口の名前だったので、
  窓口と一緒に無くなった

## 確かめたこと

- **同じ結果になるか**: 整理の前と後で52通りのコマンドを動かし、出てきたファイルと表示を比べた。違ったのは、
  保存先の書き方、`--help` とオペラの説明文（古い記述を直した）、上の枠の不具合を直したページだけ
- **クラウド**: 環境は前と同じもの（作り直しは起きない）。同じ動画を復元し直すと、関節の差は中央値 0.04 mm・
  最大 0.6 mm。2つ同時に起動しても落ちない
- **通し**: 切り出した1本から、復元・記録・並べるページ・レポートまでを、コマンドだけで通した（2.9分）
- **テスト**: 278件すべて通る
