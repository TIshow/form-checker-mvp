#!/usr/bin/env python3
"""比較ビューア用のデータを作る（issue #7）。

    python tools/make_compare.py \
        --mine output/serve --mine-fps 60 \
        --ref  output/zverev2 --ref-fps 240

各クリップについて、指標・フェーズ・関節列・回転を1つのJSONにまとめる。
関節「位置」ではなく「回転」も出すのが要点で、これを同じアバターに流し込めば
体格差が消え、残る差は技術の差だけになる。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis  # noqa: E402
from core import detect_up_axis  # noqa: E402
from core.skeleton import FOOT_IDS  # noqa: E402
from pipeline import camera  # noqa: E402
from pipeline.files import PAGES, write_json  # noqa: E402
from pipeline.reconstruction import find_result  # noqa: E402


def quality(joints: np.ndarray, phases: dict) -> dict:
    """この復元が比較に使えるかの目安。UI で警告を出すために持たせる。

    復元が壊れていても数値は出てしまうので、素材の側の問題を
    「解析の結果」と取り違えないよう、判断材料を一緒に運ぶ。
    """
    ax, sg = detect_up_axis(joints)
    feet = joints[:, FOOT_IDS][..., ax] * sg
    standing = float(np.median(feet.min(axis=1)))
    span = int(phases["contact"] - phases["loading"])

    issues = []
    # GVHMR は地面を y≈0 に置く。立位の足がそこから離れていれば追跡が怪しい。
    if standing > 0.15:
        issues.append(f"復元が接地していない（立位の足が {standing*100:.0f}cm 浮いている）")
    if span < 3:
        issues.append(f"沈み込みと打点がほぼ同じフレーム（{span}フレーム差）"
                      "＝サーブ動作が検出できていない")
    return {"standing_foot_m": round(standing, 3), "phase_span": span,
            "issues": issues}


def bundle(joints_dir: str, fps: float, label: str,
           video: str | None = None,
           trim: tuple[float | None, float | None] = (None, None)) -> dict:
    d = Path(joints_dir)
    path = find_result(d, "joints.npy")
    if path is None:
        raise SystemExit(f"{d} に、復元した関節列（gv_joints.npy か s3_joints.npy）がありません")
    joints = np.load(path)
    res = analysis.analyze_json(joints, fps)
    res["label"] = label
    res["fps"] = fps
    res["quality"] = quality(joints, res["metrics"]["phases"])

    # 元動画があるなら、カメラが動いていないかも見る（issue #8）。
    # 動いていると世界座標が汚染され、跳躍や伸び上がりの数値が意味を失う。
    # 関節列だけからは判別できない（接地足の滑りはサーブ本来の動きと区別がつかない）。
    if video:
        try:
            cam = camera.analyze(video, *trim)
            res["quality"]["camera"] = {
                "motion_per_sec": round(cam["motion_per_sec"], 5),
                "is_static": cam["is_static"],
            }
            res["quality"]["issues"] += camera.summarize(cam)
        except SystemExit as e:      # imageio 未導入など。解析自体は続ける
            print(f"⚠️ カメラ運動を調べられませんでした: {e}")

    pose_path = find_result(d, "pose.npz")
    if pose_path:
        p = np.load(pose_path)
        res["pose"] = {k: p[k].round(5).tolist() for k in p.files}
    else:
        print(f"⚠️ {d} に回転（gv_pose.npz）が無いので、アバターは表示できません")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="比較ビューア用データの生成")
    ap.add_argument("--mine", required=True, help="自分の結果ディレクトリ")
    ap.add_argument("--mine-fps", type=float, required=True)
    ap.add_argument("--mine-label", default="あなた")
    ap.add_argument("--mine-video", help="元動画（カメラ運動の点検に使う）")
    ap.add_argument("--ref", required=True, help="お手本の結果ディレクトリ")
    ap.add_argument("--ref-fps", type=float, required=True)
    ap.add_argument("--ref-label", default="お手本")
    ap.add_argument("--ref-video", help="元動画（カメラ運動の点検に使う）")
    ap.add_argument("--ref-trim", nargs=2, type=float, metavar=("開始", "終了"),
                    help="お手本を復元したときのトリム区間（秒）")
    ap.add_argument("--out", type=Path, default=PAGES, help="出力先のフォルダ（既定 web/data）")
    args = ap.parse_args()

    ref_trim = tuple(args.ref_trim) if args.ref_trim else (None, None)
    for key, src, fps, label, video, trim in [
        ("mine", args.mine, args.mine_fps, args.mine_label,
         args.mine_video, (None, None)),
        ("reference", args.ref, args.ref_fps, args.ref_label,
         args.ref_video, ref_trim),
    ]:
        b = bundle(src, fps, label, video, trim)
        path = args.out / f"{key}.json"
        nans = write_json(path, b)
        ph = b["metrics"]["phases"]
        size = path.stat().st_size / 1e6
        print(f"✅ {path}  ({size:.1f} MB)  {label}: "
              f"{b['metrics']['n_frames']}フレーム @{fps:.0f}fps  "
              f"沈み込み{ph['loading']} → 打点{ph['contact']}")
        if nans:
            print(f"   ℹ️ 数値が出せず null にした項目: {', '.join(nans)}")
        for msg in b["quality"]["issues"]:
            print(f"   ⚠️ {msg.replace('**', '')}")   # 強調記法は UI 側で解釈する


if __name__ == "__main__":
    main()
