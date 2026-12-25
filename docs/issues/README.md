# Issues

作業単位の計画書。設計・理由の**正本はここ（リポジトリ）**で管理し、
GitHub issue は追跡用にミラーする。

## 運用ルール

1. 方針・複数セッションにまたがる作業は `docs/issues/NNN-*.md` に書く（正本）
2. 追跡したくなったら `gh issue create` で GitHub にミラーし、相互にリンクする
   （issue本文は正本へのリンク＋要約に留め、二重管理を避ける）
3. コミットメッセージで issue 番号を参照する（`Closes #N` で自動クローズ）

### 完了時（削除しない）

- コミットで `Closes #N` → GitHub issue が自動クローズ
- 正本の `Status:` を `Done` にし、完了日を記入（**ファイルは残す**）
- 残すべき結論を「生きたdoc」（[REDESIGN.md](../REDESIGN.md) や各 README）に移植
- 下の表の状態を更新

docは消さない。完了後の価値は手順ではなく「なぜそうしたか」にあり、
再検討を防ぐ。ただし未来形の記述が現状と食い違うと誤誘導するため、
**結論は生きたdocへ移植**し、issue doc は記録として残す。

## 一覧

| # | タイトル | GitHub | Status |
|---|---|---|---|
| [001](001-contact-and-phase-detection.md) | フェーズ検出を「自動検出→人が微調整」にし、打点を打球音で精密化 | [#1](https://github.com/TIshow/form-checker-mvp/issues/1) | Open |
| [002](002-modal-gvhmr-backend.md) | GVHMR を Modal のサーバーレスGPUで動かす | [#2](https://github.com/TIshow/form-checker-mvp/issues/2) | ✅ Done |
| [003](003-web-app.md) | Web アプリ化（アップロード → フィードバック + 3Dビューア） | [#3](https://github.com/TIshow/form-checker-mvp/issues/3) | Open |
| [004](004-3d-annotations.md) | 3D空間に貼り付く注釈（回しても追従） | [#4](https://github.com/TIshow/form-checker-mvp/issues/4) | Open |
| [005](005-avatar-retargeting.md) | 自分のサーブをアバター（VRM）で再生する | [#5](https://github.com/TIshow/form-checker-mvp/issues/5) | ✅ Done |
| [006](006-racket-tracking.md) | ラケットを追跡する | [#6](https://github.com/TIshow/form-checker-mvp/issues/6) | Open |
| [007](007-motion-transfer-comparison.md) | 同じ体に揃えて比較する（お手本の動きを自分の体で） | [#7](https://github.com/TIshow/form-checker-mvp/issues/7) | Open |
| [008](008-moving-camera-slam.md) | カメラが動く素材で世界座標が壊れる（跳躍が再現されない） | — | Open（カメラごと移動する素材だけ。向きの変化は 025 で解決） |
| [009](009-licensing-for-productization.md) | 製品化のライセンス制約（GVHMR は条件付きで可。SMPL のモデルと YOLOv8 は外した） | — | Open（登録と確認だけ） |
| [010](010-outcome-measurement.md) | 結果を測る（ボール速度・コース・ポイント） | — | Open |
| [011](011-commercial-architecture.md) | 商用化に向けた構成の転換（三脚前提・蒸留・結果計測） | — | Open |
| [012](012-commercial-multidomain-direction.md) | 商用化と複数分野への展開方針・現行コードからの移行 | — | Superseded（方針は 021） |
| [013](013-posture-and-voice.md) | 姿勢 × 響き（オペラの結果を音声で測る） | — | Open |
| [014](014-golf-sam3d-tilt-diagnosis.md) | ゴルフのSAM前傾差：座標・推定・後処理の切り分けと修正順 | — | Closed（ゴルフは GEM-X と GVHMR に絞った。成果物は削除） |
| [015](015-golf-gemx-pose-refinement.md) | ゴルフのGEM-X精度：同一フレーム診断と改善実験 | — | Closed（不採用・018 でリセット） |
| [016](016-golf-refinement-rejection.md) | 補正不採用：2D色順・奥行き・床表示の追加診断と修正順 | — | Closed（記録。018 でリセット） |
| [017](017-gemx-temporal-accuracy-plan.md) | GEM-Xの時系列精度：DDIM経路の検証と比較計画 | — | Closed（記録。018 でリセット） |
| [018](018-golf-gemx-from-scratch.md) | ゴルフ × GEM-X を 0 から積み上げる（上流に手を入れない） | — | Closed（GEM-X は 021 で撤去） |
| [019](019-gemx-toward-gvhmr.md) | GEM-X を GVHMR の水準に近づける（入力修正 → 同期撮影 → 追加学習） | — | Won't do（GVHMR が使えるため。021） |
| [020](020-evidence-coach.md) | 根拠付きの改善点と練習メニューを生成AIで出す | — | 実装済み（レッスンのレポートにも対応）・根拠収集継続 |
| [**021**](021-mvp-direction.md) | **MVP の方針: レッスンで使う道具（テニスから始める。現在の正本）** | — | **進行中** |
| [022](022-code-cleanup.md) | コードの整理: 動画からページまでの流れを1か所に集め、使わないものを外す | — | ✅ Done |
| [023](023-upload-screen.md) | アップロードの画面: 動画を入れて本人の打球を選ぶと、比べるページとレポートができる | — | ✅ Done |
| [024](024-one-format.md) | 形を1つに揃える: 前の形の結果・ページ・道具を片づけ、これからは1つの形で貯める | — | ✅ Done |
| [025](025-serve-and-reference.md) | サーブを、いまの形で見られるようにする: お手本の動画の、速さとカメラの動きも直す | — | ✅ Done |
| [026](026-own-skeleton.md) | 人体モデル（SMPL / SMPL-X）を使わずに復元する | — | ✅ Done |
| [027](027-baseball-pitching.md) | 野球の投球を、テニスと同じ画面で使えるようにする | — | ✅ Done（ほかの人の投球での確認が残る） |
