# analysis — アプリ層

[core/](../core/)（計測）と [domains/](../domains/)（競技）をつないで、数字を意味にする層。
動画や記録のファイルには触らない（それは [pipeline/](../pipeline/)）。

| ファイル | 役割 |
|---|---|
| `__init__.py` | 1本の関節データ → 指標・改善点・画面に渡す JSON |
| `__main__.py` | 上をコマンドで動かす（`python -m analysis`） |
| `progress.py` | 前回との比較（下の節） |
| `stats.py` | 2つの群の差が、偶然で説明できるかの検定 |
| `lesson_coach.py` | レッスン1回ぶんの数字から、AIレポート（まとめ・直すところ・練習メニュー）を作る |
| `coach.py` | 1本の解析に付ける改善点（ゴルフ・オペラ）。根拠表と、作法の検査はここにある |

```python
import analysis

metrics, feedback = analysis.analyze(joints, fps=60)                # テニス
metrics, feedback = analysis.analyze(joints, 60, "golf_swing")      # ゴルフ
print(analysis.format_report(metrics, feedback))

res = analysis.analyze_json(joints, 60)   # Web/ビューア用（numpy を残さない）
```

ドメインを省略するとテニスのサーブになる（`domains.DEFAULT`）。

## CLI

```bash
python -m analysis --list
python -m analysis --joints gv_joints.npy --fps 120
python -m analysis --joints out/joints.npy --fps 60 --domain golf_swing --save out
```

## 入力

`backend/` が出力する関節ファイル 1つ。

| ファイル | 形状 | 内容 |
|---|---|---|
| `gv_joints.npy` | (F, 24, 3) | SMPL 24関節の world座標 [m] |

他の骨格（SAM 3D Body の MHR など）は `core.convert` で並べ替えてから渡す。
重心・上軸・利き側はすべて関節から導出するので、入力はこの1ファイルでよい。

## テスト

```bash
uv pip install -e ".[dev]"
pytest
```

`tests/synth.py` が合成サーブを生成する。タイミングは秒で定義してあり、
fps を変えても同じ実時間の動作になる。このテストは実際に2つのバグを検出した。
閾値やルールを触ったら必ず走らせること。

## 前回との比較（`progress.py`）

1回に複数本を撮って群どうしで比べ、ばらつきを超えた差だけを「変わった」と言う。
どの競技でも使える。競技ごとに違うもの（向きの名前・利き側・比べる指標）は `domains/` が持つ。
判定の考え方と確認結果は [issue 021](../docs/issues/021-mvp-direction.md) の段階 4。
