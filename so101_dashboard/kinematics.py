"""SO-101 forward kinematics, inverse kinematics, and collision checks.

Inverse kinematics uses lerobot.model.kinematics.RobotKinematics, which solves
the official ``so101_new_calib.urdf`` with Placo. The five arm joints are the
solver joints. The gripper is a separate jaw and is masked so the solver cannot
move it.

Coordinate frames, all in meters:

- Robot base is the URDF world of ``base_link``. +Z is up, along the shoulder-pan
  axis. At the zero joint pose the arm extends toward +X, and +Y completes a
  right-handed frame. Cartesian keys and buttons are displacements in this frame.
- The table uses the same axes. The desk-height offset is applied only to the
  displayed height and the collision floor. It is not added to an IK target.
- The controlled end effector is ``gripper_frame_link``. It is fixed to
  ``gripper_link`` by about (−7.9, −0.2, −98.1) mm and a 180° pitch. XYZ
  commands translate that origin and keep the orientation measured at the keypress.
- The camera image is rotated 180° for display. There is no camera-to-base
  calibration, so commands are not camera-relative.

Motor degrees are the calibrated encoder reading about the middle of each joint
range. The URDF zero is a different pose, so each arm joint has an offset and a
sign. The offset is the motor reading, in degrees, while that joint sits at its
URDF zero. The sign is +1 when a positive motor change rotates the joint in the
URDF axis direction. The calibration file is not modified here.
"""

from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from lerobot.model.kinematics import RobotKinematics

from so101_dashboard.limits import ARM_JOINTS, GRIPPER

ROBOT_DIR = Path(__file__).resolve().parent / "robot_description"
URDF_PATH = ROBOT_DIR / "so101_new_calib.urdf"
TARGET_FRAME = "gripper_frame_link"

# Motor degrees at the URDF zero pose. Replace each value with the live reading
# taken while the arm is held in that pose: arm extended along +X, +Z up the
# shoulder-pan axis. Sign +1 keeps the motor and URDF axes in the same direction.
JOINT_OFFSET_DEG: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 0.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
}
JOINT_SIGN: dict[str, int] = {
    "shoulder_pan": 1,
    "shoulder_lift": 1,
    "elbow_flex": 1,
    "wrist_flex": 1,
    "wrist_roll": 1,
}
ZERO_PATH = Path(__file__).resolve().parent / "joint_zero.json"

# Jaw angle in the URDF. LeRobot gripper 0 is closed and 100 is fully open.
GRIPPER_URDF_LOWER = -0.174533
GRIPPER_URDF_UPPER = 1.74533

MOVING_LINKS = (
    "shoulder_link",
    "upper_arm_link",
    "lower_arm_link",
    "wrist_link",
    "gripper_link",
    "moving_jaw_so101_v1_link",
)
ADJACENT_LINKS = {
    frozenset(pair)
    for pair in (
        ("base_link", "shoulder_link"),
        ("shoulder_link", "upper_arm_link"),
        ("upper_arm_link", "lower_arm_link"),
        ("lower_arm_link", "wrist_link"),
        ("wrist_link", "gripper_link"),
        ("gripper_link", "moving_jaw_so101_v1_link"),
    )
}

POSITION_TOLERANCE_M = 0.005
ORIENTATION_TOLERANCE_RAD = np.deg2rad(5.0)
# Matches RobotKinematics' default. A stiffer orientation weight blocks sideways
# moves that this 5-DOF arm can only make with a small orientation change.
ORIENTATION_WEIGHT = 0.01
# A 1 cm keypress may leave the requested axis by this much, including during the move.
AXIS_LATERAL_TOLERANCE_M = 0.003
AXIS_PROGRESS_FRACTION = 0.7
MAX_CARTESIAN_STEP_M = 0.01
PATH_SAMPLES = 8


def _joint_sign(name: str) -> int:
    sign = JOINT_SIGN[name]
    if sign not in (1, -1):
        raise ValueError(f"{name} sign must be 1 or -1.")
    return sign


def motor_to_urdf_deg(name: str, motor_deg: float) -> float:
    """URDF joint angle, in degrees, for a calibrated motor reading."""
    return _joint_sign(name) * (float(motor_deg) - JOINT_OFFSET_DEG[name])


def urdf_to_motor_deg(name: str, urdf_deg: float) -> float:
    """Calibrated motor reading, in degrees, for a URDF joint angle."""
    return JOINT_OFFSET_DEG[name] + _joint_sign(name) * float(urdf_deg)


def motor_to_urdf_vector(motor_deg: np.ndarray) -> np.ndarray:
    return np.array(
        [motor_to_urdf_deg(name, motor_deg[index]) for index, name in enumerate(ARM_JOINTS)],
        dtype=float,
    )


def urdf_to_motor_vector(urdf_deg: np.ndarray) -> np.ndarray:
    return np.array(
        [urdf_to_motor_deg(name, urdf_deg[index]) for index, name in enumerate(ARM_JOINTS)],
        dtype=float,
    )


def load_joint_zero() -> None:
    """Load a saved zero pose, if one has been recorded from the dashboard."""
    if not ZERO_PATH.is_file():
        return
    data = json.loads(ZERO_PATH.read_text())
    offsets = data.get("offset_deg", {})
    signs = data.get("sign", {})
    for name in ARM_JOINTS:
        if name in offsets:
            value = float(offsets[name])
            if not np.isfinite(value):
                raise ValueError(f"Saved zero for {name} is not finite.")
            JOINT_OFFSET_DEG[name] = value
        if name in signs:
            sign = int(signs[name])
            if sign not in (1, -1):
                raise ValueError(f"Saved sign for {name} must be 1 or -1.")
            JOINT_SIGN[name] = sign


def set_joint_zero(motor_positions: dict[str, float]) -> dict[str, float]:
    """Store the current motor readings as the URDF zero. Does not move the arm."""
    offsets = {}
    for name in ARM_JOINTS:
        value = float(motor_positions[name])
        if not np.isfinite(value):
            raise ValueError(f"{name} reading is not finite.")
        offsets[name] = value
    JOINT_OFFSET_DEG.update(offsets)
    ZERO_PATH.write_text(
        json.dumps({"offset_deg": dict(JOINT_OFFSET_DEG), "sign": dict(JOINT_SIGN)}, indent=2) + "\n"
    )
    return dict(JOINT_OFFSET_DEG)


load_joint_zero()


def gripper_norm_to_rad(norm: float) -> float:
    unit = min(1.0, max(0.0, float(norm) / 100.0))
    return GRIPPER_URDF_LOWER + unit * (GRIPPER_URDF_UPPER - GRIPPER_URDF_LOWER)


def rotation_error_rad(current: np.ndarray, desired: np.ndarray) -> float:
    relative = current[:3, :3].T @ desired[:3, :3]
    cosine = (float(np.trace(relative)) - 1.0) / 2.0
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _load_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:1000].lower():
        vertices = []
        for line in data.decode("utf-8", errors="ignore").splitlines():
            parts = line.split()
            if parts and parts[0] == "vertex":
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        return np.asarray(vertices, dtype=float)
    count = struct.unpack_from("<I", data, 80)[0]
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertex", "<f4", (3, 3)), ("attr", "<u2")])
    triangles = np.frombuffer(data, dtype=dtype, count=count, offset=84)
    return np.asarray(triangles["vertex"].reshape(-1, 3), dtype=float)


def _link_name(body_name: str) -> str:
    link, _, suffix = body_name.rpartition("_")
    if suffix.isdigit() and link:
        return link
    return body_name


class SO101Kinematics:
    def __init__(self, urdf_path: Path = URDF_PATH):
        self.model = RobotKinematics(
            str(urdf_path),
            target_frame_name=TARGET_FRAME,
            joint_names=list(ARM_JOINTS),
        )
        self.model.solver.mask_dof(GRIPPER)
        self._points = self._load_link_points(urdf_path)

    def _load_link_points(self, urdf_path: Path) -> dict[str, np.ndarray]:
        root = ET.parse(urdf_path).getroot()
        points: dict[str, list[np.ndarray]] = {name: [] for name in MOVING_LINKS}
        for link in root.findall("link"):
            name = link.get("name")
            if name not in points:
                continue
            for collision in link.findall("collision"):
                mesh = collision.find("geometry/mesh")
                if mesh is None:
                    continue
                origin = collision.find("origin")
                xyz = np.zeros(3)
                rotation = np.eye(3)
                if origin is not None:
                    if origin.get("xyz"):
                        xyz = np.array([float(value) for value in origin.get("xyz", "").split()])
                    if origin.get("rpy"):
                        roll, pitch, yaw = (float(value) for value in origin.get("rpy", "").split())
                        rotation = _rpy_matrix(roll, pitch, yaw)
                filename = mesh.get("filename", "")
                vertices = _load_stl_vertices(urdf_path.parent / filename)
                if len(vertices) > 900:
                    vertices = np.ascontiguousarray(vertices[:: max(1, len(vertices) // 900)])
                # Large mesh multiplies trip a BLAS warning on tiny values. The points stay finite.
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    transformed = vertices @ rotation.T + xyz
                if not np.isfinite(transformed).all():
                    raise ValueError(f"Collision mesh for {name} produced non-finite points.")
                points[name].append(transformed)
        return {name: np.vstack(chunks) for name, chunks in points.items() if chunks}

    def set_configuration(self, arm_deg: np.ndarray, gripper_norm: float) -> None:
        self.model.forward_kinematics(motor_to_urdf_vector(arm_deg))
        self.model.robot.set_joint(GRIPPER, gripper_norm_to_rad(gripper_norm))
        self.model.robot.update_kinematics()

    def end_effector_pose(self, arm_deg: np.ndarray, gripper_norm: float) -> np.ndarray:
        self.set_configuration(arm_deg, gripper_norm)
        return np.array(self.model.robot.get_T_world_frame(TARGET_FRAME), dtype=float)

    def inverse(
        self, seed_deg: np.ndarray, desired_pose: np.ndarray, gripper_norm: float
    ) -> np.ndarray:
        self.model.robot.set_joint(GRIPPER, gripper_norm_to_rad(gripper_norm))
        solution = self.model.inverse_kinematics(
            motor_to_urdf_vector(seed_deg),
            np.asarray(desired_pose, dtype=float),
            position_weight=1.0,
            orientation_weight=ORIENTATION_WEIGHT,
        )
        self.model.robot.set_joint(GRIPPER, gripper_norm_to_rad(gripper_norm))
        self.model.robot.update_kinematics()
        return urdf_to_motor_vector(np.asarray(solution[: len(ARM_JOINTS)], dtype=float))

    def lowest_point(self, arm_deg: np.ndarray, gripper_norm: float) -> float:
        self.set_configuration(arm_deg, gripper_norm)
        lowest = np.inf
        for link, local_points in self._points.items():
            world = np.array(self.model.robot.get_T_world_frame(link), dtype=float)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                transformed = local_points @ world[:3, :3].T + world[:3, 3]
            if not np.isfinite(transformed).all():
                raise ValueError(f"Could not place the {link} mesh in the base frame.")
            lowest = min(lowest, float(np.min(transformed[:, 2])))
        return lowest

    def self_collision(self, arm_deg: np.ndarray, gripper_norm: float) -> str | None:
        self.set_configuration(arm_deg, gripper_norm)
        for contact in self.model.robot.self_collisions(True):
            first = _link_name(str(contact.bodyA))
            second = _link_name(str(contact.bodyB))
            if frozenset((first, second)) in ADJACENT_LINKS:
                continue
            return f"{first} contacts {second}"
        return None


def joint_vector(positions: dict[str, float]) -> np.ndarray:
    return np.array([float(positions[name]) for name in ARM_JOINTS], dtype=float)
