"""競技に依存しない計測の層。どのファイルに何があるかは core/README.md。

競技ごとの局面・指標・判定は domains/ にある。この層を触るのは
「測り方そのもの」が変わるときだけで、頻度は低い。
"""

from __future__ import annotations

from .geometry import (
    angle_from_axis, angular_speed, horizontal, horizontal_angle,
    joint_angle, smooth, unit,
)
from .kinematics import (
    Kinematics, compute_com, detect_up_axis, dominant_side_by_peak_height,
)
from .skeleton import FOOT_IDS, N_JOINTS, SEGMENTS, SIDED

__all__ = [
    "Kinematics", "compute_com", "detect_up_axis",
    "dominant_side_by_peak_height",
    "angle_from_axis", "angular_speed", "horizontal", "horizontal_angle",
    "joint_angle", "smooth", "unit",
    "FOOT_IDS", "N_JOINTS", "SEGMENTS", "SIDED",
]
