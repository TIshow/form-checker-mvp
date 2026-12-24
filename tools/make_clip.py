#!/usr/bin/env python3
"""1本のクリップを web/clip.html で見られる形にする（競技を問わない）。

    python tools/make_clip.py \
        --joints output_pitch_s3/s3_joints.npy --fps 24 \
        --domain baseball_pitch \
        --video videos/baseball/baseball_pitcher_form.mp4 \
        --label "投球フォーム解析"

`make_compare.py`（2本を比べる）と違い、
**1本を1つの手法で見る**ための最小の道具。人に見せるのはたいていこれ。

## 元動画を並べて出す

3D骨格だけだと「本当にこの人の動きなのか」が伝わらない。元動画を横に置いて
フレームを同期させる。動画は `web/data/` へコピーする（`.gitignore` 済み）。

## 指標のラベルはドメインが持つ

キー名（`stride_ratio`）をそのまま見せても通じないので、各ドメインの
`metric_labels` / `phase_labels` を使う。**向きの説明も一緒に出す**
——「膝角は小さいほど深い」を書かずに数字だけ見せて、読み違えが起きた。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis  # noqa: E402
import domains  # noqa: E402
from analysis import progress  # noqa: E402
from core.anchor import pin_feet_by_video, still_feet  # noqa: E402
from core.filter import smooth_pose  # noqa: E402

#: 局面の色。表示側の THREE と合わせる（0xRRGGBB）
PHASE_COLORS = [0xF59E0B, 0xEF4444, 0x22C55E, 0x3B82F6, 0xA855F7]


def sanitize(obj):
    """NaN / Inf を null にする。JSON.parse が落ちるのを防ぐ。

    指標が「測れなかった」ことを NaN で表すので、これは日常的に出る。
    表示側は null を「測定できません」と出す。
    """
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def copy_video(src: Path, dest: Path, max_width: int) -> None:
    """元動画を web/data/ へ。幅が大きすぎるときは縮める。

    4K のまま置くと、表示は 500px 足らずの箱なのにブラウザが 4K を
    デコードし続ける（実際に描画されず真っ黒になった）。送る用の
    ファイルも無駄に重くなる。
    """
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = "ffmpeg"
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(src),
           "-vf", f"scale='min({max_width},iw)':-2",
           "-c:v", "libx264", "-preset", "fast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           # 音声は残す（オペラは音が本体。以前は -an で落としていて再生しても無音だった）
           "-c:a", "aac", "-b:a", "128k", str(dest)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except Exception as e:
        print(f"⚠️ 縮小できなかったのでそのままコピーします: {e}")
        shutil.copy2(src, dest)


def _check_image_x(joints_path: Path, J: np.ndarray) -> None:
    """生カメラ座標の x が画像の左右と同じ向きかを、人物検出の箱で検算する。

    表示側は「被写体はカメラの +Z 側（OpenCV）」を前提に視点を置いている。
    一度この向きを取り違えて左右逆のデモを作った。箱（画像座標）があれば
    機械的に確かめられる。

    箱の中心は、腕を広げただけでも動く。だから骨盤ではなく、**全関節を画像に写した幅の中心**と
    比べる。骨盤で比べていたときは、その場で打つバックハンドを「左右が逆」と誤って止めた
    （相関 −0.11。この方法なら +0.89。実際の18本で +0.76〜+1.00、鏡像にすると同じ大きさの負）。
    """
    bp = joints_path.with_name("s3_boxes.npy")
    if not bp.exists():
        return
    boxes = np.load(bp)
    n = min(len(boxes), len(J))
    cx = (boxes[:n, 0] + boxes[:n, 2]) / 2
    u = J[:n, :, 0] / J[:n, :, 2]
    mid = (u.min(axis=1) + u.max(axis=1)) / 2
    r = float(np.corrcoef(cx, mid)[0, 1]) if cx.std() >= 1.0 and mid.std() >= 1e-3 else 0.0
    if abs(r) < 0.5:
        print("   向きの検算: 動きが小さく、左右が映像と合うかを判定できません。目で確かめてください")
        return
    if r < 0:
        raise SystemExit(
            f"生座標の x と画像の x が逆向きです（相関 {r:+.2f}）。"
            "表示の左右が反転します。復元手法の座標系の慣習を確認してください")
    print(f"   向きの検算: 生x と 画像x の相関 {r:+.2f}（同符号。左右は映像と一致）")


def build(joints_path: str, fps: float, domain: str, label: str,
          video: str | None, out: Path, max_width: int = 1280,
          playback_fps: float | None = None, start: float = 0.0,
          smooth_to_fps: float | None = None, coords: str | None = None,
          end: float | None = None, level_from: str | None = None,
          anchor: bool | None = None, renders: list[str] | None = None,
          audio: bool | None = None, f0_range: str | None = None,
          contact: float | None = None, view: str | None = None,
          tripod: bool = False) -> dict:
    J = np.load(joints_path)
    if end is not None:
        # 解析に使う範囲を末尾で切る（動画は切らない）。関節のフレーム i は
        # 元動画の start + i/再生fps 秒に当たる。
        n = int(round((end - start) * (playback_fps or fps)))
        J = J[: max(n, 3)]
    d = domains.get(domain)
    level_window = None
    if level_from:
        a, _, b = level_from.partition(":")
        level_window = (float(a) - start, float(b) - start)   # 動画秒 → 関節の秒
    # 座標系は、復元ファイルの名前の頭から決める（GVHMR だけのものは世界座標、ほかはカメラ座標）。
    # カメラ座標なら、表示側が「撮影カメラの位置」に視点を置ける。--coords で上書きできる。
    kind = progress.kind_of_file(joints_path)
    coords = coords or ("camera" if kind in progress.IN_CAMERA else "world")
    is_camera = coords == "camera"
    # 既定で接地足を固定する（core/anchor.py）: カメラ座標の復元は体全体の位置が
    # ゆらぎ、床を滑って見える。
    use_anchor = is_camera if anchor is None else anchor
    known = None if contact is None else {"contact": contact - start}     # 動画の秒 → 関節の秒
    res = analysis.analyze_json(J, fps, domain, smooth_to_fps, level_window, use_anchor, known)
    if tripod and use_anchor:
        if not is_camera or level_from:
            raise SystemExit("--tripod は、カメラ座標の復元（gs_ か s3_）で --level-from なしのときだけ使えます")
        runs = None
        if kind == "gs":                # 組み合わせるときにならしてあるので、足が止まっているかは元のほうで見る
            B = np.load(Path(joints_path).with_name("s3_joints.npy"))[:len(J)]
            runs = still_feet(smooth_pose(B - B[:, :1], fps) + B[:, :1], fps)
        pinned = pin_feet_by_video(np.array(res["measurement_joints"]), fps, runs)
        if pinned is None:
            print("   足: 映像で止まっている足が見つからないため、足の高さで留めました")
        else:
            res["joints"] = pinned.round(4).tolist()
            res["processing"]["display_anchor"] = {"method": "pin_feet_by_video"}
    res["anchored"] = bool(use_anchor)
    m = res["metrics"]
    ph = m.get("phases", {})

    res["label"] = label
    res["fps"] = fps
    res["coords"] = coords
    if is_camera:
        _check_image_x(Path(joints_path), J)
    # スロー映像は「撮影fps」と「再生fps」が違う。指標は撮影fpsで計算し、
    # 動画の同期は再生fpsで行う。混ぜると動画が10倍速で走るか止まるかする。
    res["video_fps"] = playback_fps or fps
    res["video_start_s"] = start
    res["source"] = joints_path
    res["domain_label"] = d.label

    # 表示に必要な「言葉」をドメインから引いて同梱する。
    # 表示側にハードコードすると競技を足すたびに HTML を触ることになる。
    res["headline"] = [
        {"key": k,
         "label": d.metric_labels.get(k, (k, "", 2, ""))[0],
         "unit": d.metric_labels.get(k, (k, "", 2, ""))[1],
         "digits": d.metric_labels.get(k, (k, "", 2, ""))[2],
         "note": d.metric_labels.get(k, (k, "", 2, ""))[3],
         "value": m.get(k)}
        for k in d.headline
        if view is None or k not in progress.unreliable(domain, view, progress.METHODS.get(kind))
    ]
    res["phase_list"] = [
        {"key": k, "label": d.phase_labels.get(k, k), "frame": int(v),
         "t": round(int(v) / fps, 2),
         "color": PHASE_COLORS[i % len(PHASE_COLORS)]}
        for i, (k, v) in enumerate(ph.items()) if isinstance(v, int)
    ]
    # 骨格の色替えに使う（web/skeleton.js が clip.highlight を見る）
    res["highlight"] = [{"frame": p["frame"], "color": p["color"]}
                        for p in res["phase_list"]]
    res["note"] = m.get("phases_note", "")
    res["judged"] = bool(res.get("feedback"))

    # 毎フレームの姿勢系列（ドメインが series() を持つとき）。音声と同じ時間軸に並べる
    if hasattr(d, "series"):
        _, kin = analysis.kinematics_for(J, fps, domain, smooth_to_fps, level_window, False)
        labels = getattr(d, "series_labels", {})
        res["series"] = {k: {"label": labels.get(k, (k, "", 1, ""))[0],
                             "unit": labels.get(k, (k, "", 1, ""))[1],
                             "digits": labels.get(k, (k, "", 1, ""))[2],
                             "values": np.asarray(v, dtype=float).round(3).tolist()}
                         for k, v in d.series(kin).items()}

    # 音声（issue 013）。既定はオペラだけ。スロー映像は時間軸が合わないので付けない
    want_audio = (domain == "opera_posture") if audio is None else audio
    if want_audio and video and (playback_fps or fps) == fps:
        from core import audio as audio_mod
        n = int(m["n_frames"])
        fr = tuple(float(v) for v in f0_range.split(":")) if f0_range else audio_mod.F0_RANGE
        a = audio_mod.analyze(video, fps, n, start, f0_range=fr)
        res["audio"] = {
            "sr": a["sr"], "formant_band_hz": a["formant_band_hz"], "f0_range_hz": a["f0_range_hz"],
            "note": a["note"] + f"。F0 の探索範囲 {fr[0]:.0f}〜{fr[1]:.0f} Hz",
            "series": {k: {"label": audio_mod.SERIES_LABELS[k][0], "unit": audio_mod.SERIES_LABELS[k][1],
                           "digits": audio_mod.SERIES_LABELS[k][2], "note": audio_mod.SERIES_LABELS[k][3],
                           "values": np.asarray(v, dtype=float).round(2).tolist()}
                       for k, v in a["series"].items()},
            "voiced": [bool(x) for x in a["voiced"]],
            "summary": [{"key": k, "label": audio_mod.SUMMARY_LABELS[k][0], "unit": audio_mod.SUMMARY_LABELS[k][1],
                         "digits": audio_mod.SUMMARY_LABELS[k][2], "note": audio_mod.SUMMARY_LABELS[k][3],
                         "value": a["summary"].get(k)} for k in audio_mod.SUMMARY_LABELS],
        }
        sm = a["summary"]
        print(f"   音声: 有声 {sm['voiced_fraction'] * 100:.0f}%  SPR {sm['spr_mean_db']}  "
              f"F0 {sm['f0_mean_hz']}  ビブラート {sm['vibrato_rate_hz']}")

    if video:
        vp = Path(video)
        dest = out.parent / "clip_video.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy_video(vp, dest, max_width)
        res["video"] = dest.name   # clip.json と同じディレクトリ
        print(f"✅ {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
    # 復元手法が自分で描いたレンダ動画（メッシュの重ね合わせ等）。
    # 棒人間は関節だけなので、手法の「体」の推定を見るにはこちらが要る。
    res["renders"] = []
    for i, spec in enumerate(renders or []):
        label, _, src = spec.partition("=")
        if not src:
            label, src = Path(spec).stem, spec
        dest = out.parent / f"render_{i}.mp4"
        copy_video(Path(src), dest, max_width)
        res["renders"].append({"label": label, "file": dest.name})
        print(f"✅ {dest}  ({dest.stat().st_size / 1e6:.1f} MB)  {label}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="1本のクリップを見る用のデータを作る")
    ap.add_argument("--joints", required=True, help="関節 .npy")
    ap.add_argument("--fps", type=float, required=True, help="撮影フレームレート")
    ap.add_argument("--domain", default=domains.DEFAULT,
                    help=f"競技。{' / '.join(domains.names())}")
    ap.add_argument("--video", help="並べて表示する元動画（任意）")
    ap.add_argument("--label", default="", help="画面に出す名前")
    ap.add_argument("--playback-fps", type=float, default=None,
                    help="動画ファイルの再生fps（スロー映像で撮影fpsと違うとき）。既定は --fps と同じ")
    ap.add_argument("--start", type=float, default=0.0,
                    help="関節データが元動画の何秒目から始まるか（切り出して復元したとき）")
    ap.add_argument("--end", type=float, default=None,
                    help="元動画の何秒目までを解析に使うか（動画は切らない。スロー再生が"
                         "途中で実速度に戻る映像などで、末尾を外すため）")
    ap.add_argument("--level-from", default=None, metavar="開始:終了",
                    help="この区間（動画の秒）で直立している前提で水平を取る。"
                         "スマホ撮影のカメラの傾き（10〜15°）を較正する")
    ap.add_argument("--contact", type=float, default=None, metavar="秒",
                    help="打球音などで分かっている打点の時刻（動画の秒）。ストロークでは strokes.json の "
                         "contact_in_clip を渡す。無いと手の最速で代用し、数コマずれる")
    ap.add_argument("--tripod", action="store_true",
                    help="カメラを動かさずに撮った映像。映像で止まっている足を、3Dの表示でも止める")
    ap.add_argument("--view", default=None,
                    help="撮る向き（tools/lesson.py と同じ名前）。付けると、その向きと手法では当てにならない数字を出さない")
    ap.add_argument("--render", action="append", metavar="ラベル=動画",
                    help="手法が描いたレンダ動画を同梱して同期表示する（複数可）")
    ap.add_argument("--anchor", dest="anchor", action="store_true", default=None,
                    help="接地足を固定する（カメラ空間の復元では既定でオン）")
    ap.add_argument("--no-anchor", dest="anchor", action="store_false",
                    help="接地足の固定をしない")
    ap.add_argument("--audio", dest="audio", action="store_true", default=None,
                    help="動画の音声も解析して同梱する（オペラは既定 on）")
    ap.add_argument("--no-audio", dest="audio", action="store_false")
    ap.add_argument("--f0-range", default=None, metavar="低:高",
                    help="F0 を探す範囲 [Hz]。伴奏入りなら歌手の声域に絞る（例 300:1100）")
    ap.add_argument("--coords", choices=("camera", "world"), default=None,
                    help="関節の座標系。省略時は、名前が gs_ か s3_ で始まれば camera、それ以外は world")
    ap.add_argument("--smooth-to-fps", type=float, default=None,
                    help="関節列をこの fps 相当まで平滑化（単一画像モデルのスロー映像向け）")
    ap.add_argument("--max-width", type=int, default=1280,
                    help="元動画をこの幅まで縮めて置く（既定1280）")
    ap.add_argument("--name", default="",
                    help="複数のクリップを並存させる。web/data/<name>/clip.json に出し、"
                         "clip.html?clip=<name> で開く")
    ap.add_argument("--out", default="", help="出力先（--name より優先）")
    args = ap.parse_args()

    out = Path(args.out) if args.out else (
        Path("web/data") / args.name / "clip.json" if args.name else Path("web/data/clip.json"))
    d = domains.get(args.domain)
    if args.view and args.view not in d.views:
        ap.error(f"--view は次から選んでください: {', '.join(d.views)}")
    res = build(args.joints, args.fps, args.domain,
                args.label or d.label, args.video, out, args.max_width,
                args.playback_fps, args.start, args.smooth_to_fps, args.coords, args.end,
                args.level_from, args.anchor, args.render, args.audio, args.f0_range,
                args.contact, args.view, args.tripod)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sanitize(res), ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    print(f"✅ {out}  ({out.stat().st_size / 1e6:.1f} MB)  {d.label}")
    print(f"   {res['metrics']['n_frames']}フレーム @{args.fps:.0f}fps")
    for p in res["phase_list"]:
        print(f"   {p['label']:16s} frame {p['frame']:3d}  ({p['t']:.2f}s)")
    miss = [h["label"] for h in res["headline"] if h["value"] is None
            or (isinstance(h["value"], float) and not math.isfinite(h["value"]))]
    if miss:
        print(f"   ℹ️ 測定できなかった指標: {', '.join(miss)}")
    q = f"?clip={args.name}" if args.name else ""
    print(f"\n→ python web/devserver.py  →  http://127.0.0.1:8123/clip.html{q}")


if __name__ == "__main__":
    main()
