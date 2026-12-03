"""Software joint limits for this SO-101 follower.

LeRobot reports the five arm joints in degrees. The degree value is the encoder
tick relative to the midpoint of the calibrated range:

    degrees = (tick - (range_min + range_max) / 2) * 360 / (resolution - 1)

STS3215 resolution is 4096, so the divisor is 4095. The gripper is not in
degrees. Its motor uses MotorNormMode.RANGE_0_100, where 0 is closed and 100
is fully open.

Command limits come from the calibration file for this arm. Each arm joint is
held a fraction of a degree inside the encoder endpoints recorded at
calibration. The gripper uses the full 0–100 scale of that same file.
"""

from __future__ import annotations

import json
from pathlib import Path

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
GRIPPER = "gripper"
JOINTS = ARM_JOINTS + (GRIPPER,)

STS3215_RESOLUTION = 4096
CALIBRATION_MARGIN_DEG = 0.3
# One goal packet may move this far from the previous command. The encoder is
# allowed to lag behind that command.
HARD_STEP_LIMIT = 2.0


def limit_step(
    previous: dict[str, float] | None,
    goals: dict[str, float],
    span: float = HARD_STEP_LIMIT,
) -> dict[str, float]:
    """Move each joint at most `span` from the previous command toward `goals`."""
    if previous is None:
        return {name: float(goals[name]) for name in goals}
    limited: dict[str, float] = {}
    for name, goal in goals.items():
        delta = float(goal) - float(previous[name])
        if delta > span:
            delta = span
        elif delta < -span:
            delta = -span
        limited[name] = float(previous[name]) + delta
    return limited


def calibration_degree_limits(range_min: int, range_max: int) -> tuple[float, float]:
    """Return the degree values that map to the calibrated encoder endpoints."""
    mid = (range_min + range_max) / 2
    max_res = STS3215_RESOLUTION - 1
    lower = (range_min - mid) * 360.0 / max_res
    upper = (range_max - mid) * 360.0 / max_res
    return lower, upper


def effective_limits(calibration_path: Path) -> dict[str, tuple[float, float]]:
    """Return command limits from the calibration file. Does not write it."""
    calibration = json.loads(calibration_path.read_text())
    limits: dict[str, tuple[float, float]] = {}
    for name in ARM_JOINTS:
        entry = calibration[name]
        lower, upper = calibration_degree_limits(int(entry["range_min"]), int(entry["range_max"]))
        limits[name] = (lower + CALIBRATION_MARGIN_DEG, upper - CALIBRATION_MARGIN_DEG)
        if limits[name][0] >= limits[name][1]:
            raise ValueError(f"{name} calibration range is too small to command.")
    limits[GRIPPER] = (0.0, 100.0)
    return limits


def default_calibration_path(robot_id: str = "my_follower_arm") -> Path:
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

    return HF_LEROBOT_CALIBRATION / ROBOTS / "so_follower" / f"{robot_id}.json"
