"""Convert between LeRobot SO-101 joint units and MuJoCo joint angles.

LeRobot reports the five arm joints in calibrated motor degrees and the gripper
on a 0-100 scale. The Menagerie model uses the joint zero of
``so101_new_calib.urdf`` in radians. Each arm joint has a zero offset and a sign:
``assets/joint_calibration.json`` when it exists (fitted to the training videos),
otherwise the dashboard's ``so101_dashboard/joint_zero.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_JOINTS = JOINTS[:5]
LEROBOT_KEYS = tuple(f"{name}.pos" for name in JOINTS)

GRIPPER_RAD_LOWER = -0.174533
GRIPPER_RAD_UPPER = 1.74533

ZERO_PATH = Path(__file__).resolve().parents[1] / "so101_dashboard" / "joint_zero.json"
# Offsets fitted to the training videos. They describe the arm as it was calibrated when
# the dataset was recorded, which is what the policy's actions are in. Preferred over ZERO_PATH.
JOINT_CALIBRATION_PATH = Path(__file__).resolve().parent / "assets" / "joint_calibration.json"


def load_zero(path: Path | None = None) -> tuple[dict[str, float], dict[str, int]]:
    if path is None:
        path = JOINT_CALIBRATION_PATH if JOINT_CALIBRATION_PATH.is_file() else ZERO_PATH
    offsets = {name: 0.0 for name in ARM_JOINTS}
    signs = {name: 1 for name in ARM_JOINTS}
    if path.is_file():
        data = json.loads(path.read_text())
        offsets.update({k: float(v) for k, v in data.get("offset_deg", {}).items() if k in offsets})
        signs.update({k: int(v) for k, v in data.get("sign", {}).items() if k in signs})
    for name, sign in signs.items():
        if sign not in (1, -1):
            raise ValueError(f"{name} sign must be 1 or -1")
    return offsets, signs


class JointMap:
    def __init__(self, offsets: dict[str, float] | None = None, signs: dict[str, int] | None = None):
        if offsets is None or signs is None:
            loaded_offsets, loaded_signs = load_zero()
            offsets = offsets if offsets is not None else loaded_offsets
            signs = signs if signs is not None else loaded_signs
        self.offset = np.array([offsets[name] for name in ARM_JOINTS], dtype=float)
        self.sign = np.array([signs[name] for name in ARM_JOINTS], dtype=float)

    def to_sim(self, lerobot: np.ndarray) -> np.ndarray:
        """Six LeRobot values -> six MuJoCo joint angles in radians."""
        lerobot = np.asarray(lerobot, dtype=float)
        arm = np.deg2rad(self.sign * (lerobot[:5] - self.offset))
        unit = np.clip(lerobot[5] / 100.0, 0.0, 1.0)
        gripper = GRIPPER_RAD_LOWER + unit * (GRIPPER_RAD_UPPER - GRIPPER_RAD_LOWER)
        return np.append(arm, gripper)

    def to_lerobot(self, sim: np.ndarray) -> np.ndarray:
        """Six MuJoCo joint angles -> six LeRobot values."""
        sim = np.asarray(sim, dtype=float)
        arm = self.offset + self.sign * np.rad2deg(sim[:5])
        gripper = 100.0 * (sim[5] - GRIPPER_RAD_LOWER) / (GRIPPER_RAD_UPPER - GRIPPER_RAD_LOWER)
        return np.append(arm, gripper)

    def save(self, path: Path = JOINT_CALIBRATION_PATH, **extra) -> None:
        data = {
            "offset_deg": {name: round(float(v), 3) for name, v in zip(ARM_JOINTS, self.offset)},
            "sign": {name: int(v) for name, v in zip(ARM_JOINTS, self.sign)},
            **extra,
        }
        path.write_text(json.dumps(data, indent=2) + "\n")
