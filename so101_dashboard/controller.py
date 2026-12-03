"""Monitor, joint, and Cartesian control for one SO-101 arm.

The controller never sends a goal until the user enables control. A Cartesian
request moves the latched gripper target by at most 1 cm, solves inverse
kinematics, and rejects the result before any goal is written when the joints,
the height, or the arm body would be unsafe.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from so101_dashboard.kinematics import (
    AXIS_LATERAL_TOLERANCE_M,
    AXIS_PROGRESS_FRACTION,
    MAX_CARTESIAN_STEP_M,
    ORIENTATION_TOLERANCE_RAD,
    PATH_SAMPLES,
    POSITION_TOLERANCE_M,
    SO101Kinematics,
    gripper_norm_to_rad,
    joint_vector,
    motor_to_urdf_deg,
    rotation_error_rad,
    set_joint_zero,
)
from so101_dashboard.limits import ARM_JOINTS, GRIPPER, HARD_STEP_LIMIT, JOINTS, effective_limits

MODES = ("monitor", "cartesian", "joint")
DEFAULT_SPEED_DEG_S = 8.0
MAX_SPEED_DEG_S = 15.0
GRIPPER_SPEED = 10.0
ACCEL_DEG_S2 = 30.0
GRIPPER_ACCEL = 40.0
GRIPPER_NUDGE = 5.0
# The gripper frame in the URDF sits about 1.9 cm below the fingertips. With the
# jaws 2 cm off the desk, the uncorrected readout was about 0.1 cm.
DEFAULT_HEIGHT_OFFSET_M = 0.019
HEIGHT_MARGIN_M = 0.001
COMMAND_DONE_DEG = 0.25
COMMAND_DONE_GRIPPER = 0.3
# Measured FK farther than this from the commanded line means the motors did not
# follow the joint solution. Stop instead of continuing the arc.
EXECUTION_LATERAL_M = 0.008
# Finish only when the encoders' forward kinematics is this close to the target.
CARTESIAN_DONE_M = 0.003
# These servos often move slower than one encoder tick per 0.1 s while a goal is
# only a fraction of a degree ahead. Abort only after 2.5 s with no motion.
STALL_TICKS = 25

LOGGER = logging.getLogger("so101_dashboard.motion")


class DashboardController:
    def __init__(self, arm, calibration_path: Path, kinematics: SO101Kinematics | None = None):
        self.arm = arm
        self.limits = effective_limits(calibration_path)
        self.kinematics = kinematics or SO101Kinematics()
        self.connected = False
        self.estop_latched = False
        self.mode = "monitor"
        self.control_enabled = False
        self.torque_enabled = False
        self.message = "Not connected."
        self.measured: dict[str, float] | None = None
        self.commanded: dict[str, float] | None = None
        self.goal: dict[str, float] | None = None
        self.target_pose: np.ndarray | None = None
        self.actual_pose: np.ndarray | None = None
        self.min_height_m = 0.0
        self.height_offset_m = DEFAULT_HEIGHT_OFFSET_M
        self.lowest_m: float | None = None
        self.increment_m = MAX_CARTESIAN_STEP_M
        self.speed_deg_s = DEFAULT_SPEED_DEG_S
        self._velocity_cap = {name: 0.0 for name in JOINTS}
        self.diagnostic: dict | None = None
        self._line: dict | None = None
        self._cart_speed = 0.0
        self._stall_ticks = 0
        self._prev_arm: np.ndarray | None = None
        self._pending_actual = False
        self._last_tick = time.perf_counter()

    def connect(self) -> dict:
        try:
            self.arm.connect()
        except Exception as exc:
            self.connected = False
            self.message = f"Could not connect: {exc}"
            return {"ok": False, "error": self.message}
        self.connected = True
        self.estop_latched = False
        self.mode = "monitor"
        self.control_enabled = False
        self.torque_enabled = False
        self.goal = None
        self.target_pose = None
        self._read()
        self.message = "Connected. The arm will not move until you enable control."
        return {"ok": True}

    def disconnect(self) -> dict:
        self._cancel_motion()
        self.control_enabled = False
        self.mode = "monitor"
        try:
            self.arm.disconnect()
        except Exception as exc:
            self.connected = False
            self.message = f"Disconnect failed: {exc}"
            return {"ok": False, "error": self.message}
        self.connected = False
        self.torque_enabled = False
        self.message = "Disconnected."
        return {"ok": True}

    def reconnect(self) -> dict:
        self.disconnect()
        self.estop_latched = False
        return self.connect()

    def estop(self, reason: str | None = None) -> dict:
        self._cancel_motion()
        self.control_enabled = False
        self.mode = "monitor"
        self.estop_latched = True
        torque_error = None
        if self.connected:
            try:
                self.arm.disable_torque()
                self.torque_enabled = False
            except Exception as exc:
                torque_error = str(exc)
        self.message = reason or (
            "Emergency stop. Torque is off and motion is cancelled. "
            "Reconnect before enabling control. This does not cut motor power."
        )
        if torque_error:
            self.message = f"{self.message} Torque-off failed: {torque_error}"
            return {"ok": False, "error": self.message}
        return {"ok": True}

    def stop_motion(self) -> dict:
        """Stop the active interpolation without dropping torque."""
        if self.measured is not None and self.control_enabled and not self.estop_latched:
            self.commanded = dict(self.measured)
            self._clear_cartesian_progress()
            self.goal = None
            for name in JOINTS:
                self._velocity_cap[name] = 0.0
            try:
                self.commanded = self.arm.write(self.commanded, sync=True)
            except Exception as exc:
                return self.estop(f"Could not freeze the arm: {exc}")
        else:
            self._cancel_motion()
        self.message = "Movement stopped."
        return {"ok": True}

    def set_mode(self, mode: str) -> dict:
        if mode not in MODES:
            return {"ok": False, "error": "Unknown mode."}
        if self.estop_latched:
            return {"ok": False, "error": "Emergency stop is latched. Reconnect before enabling control."}
        if not self.connected or self.measured is None:
            return {"ok": False, "error": "Connect to the arm first."}
        self._cancel_motion()
        if mode == "monitor":
            self.mode = "monitor"
            self.control_enabled = False
            self.message = "Monitor mode. No movement commands are being sent."
            return {"ok": True}
        try:
            self.commanded = self.arm.write(dict(self.measured), sync=True)
            self.arm.enable_torque()
        except Exception as exc:
            self.control_enabled = False
            self.mode = "monitor"
            self.message = f"Could not enable the motors: {exc}"
            return {"ok": False, "error": self.message}
        self.torque_enabled = True
        self.control_enabled = True
        self.mode = mode
        self._latch_target_from_measurement()
        self.message = "Cartesian control is on." if mode == "cartesian" else "Joint control is on."
        return {"ok": True}

    def update_settings(
        self,
        increment_m: float,
        speed_deg_s: float,
        min_height_m: float,
        height_offset_m: float | None = None,
    ) -> dict:
        if height_offset_m is None:
            height_offset_m = self.height_offset_m
        if not np.isfinite([increment_m, speed_deg_s, min_height_m, height_offset_m]).all():
            return {"ok": False, "error": "Settings must be finite numbers."}
        if increment_m <= 0 or increment_m > MAX_CARTESIAN_STEP_M:
            return {"ok": False, "error": "The movement increment must be between 0 and 1 cm."}
        if speed_deg_s <= 0 or speed_deg_s > MAX_SPEED_DEG_S:
            return {"ok": False, "error": f"Joint speed must be between 0 and {MAX_SPEED_DEG_S:.0f} deg/s."}
        if min_height_m < -0.05 or min_height_m > 0.20:
            return {"ok": False, "error": "Minimum height must stay between -5 cm and 20 cm."}
        if height_offset_m < -0.10 or height_offset_m > 0.10:
            return {"ok": False, "error": "Desk offset must stay between -10 cm and 10 cm."}
        self.increment_m = float(increment_m)
        self.speed_deg_s = float(speed_deg_s)
        self.min_height_m = float(min_height_m)
        self.height_offset_m = float(height_offset_m)
        self.message = "Settings updated."
        return {"ok": True}

    def set_model_zero(self) -> dict:
        """Make the pose the arm is in now the URDF zero for all five arm joints."""
        if self.estop_latched:
            return {"ok": False, "error": "Emergency stop is latched. Reconnect before setting zero."}
        if not self.connected or self.measured is None:
            return {"ok": False, "error": "Connect to the arm first."}
        if self.goal is not None:
            return {"ok": False, "error": "Wait until the arm stops."}
        try:
            set_joint_zero(self.measured)
        except Exception as exc:
            return {"ok": False, "error": f"Could not store the zero pose: {exc}"}
        self._latch_target_from_measurement()
        if self.target_pose is not None:
            self.actual_pose = self.target_pose.copy()
        self.message = "This pose is now 0° for every arm joint in the model. The motors were not moved."
        return {"ok": True}

    def cartesian(self, dx: float, dy: float, dz: float, gripper: str) -> dict:
        if gripper not in {"keep", "open", "close"}:
            return {"ok": False, "error": "Gripper command must be keep, open, or close."}
        blocked = self._motion_blocked()
        if blocked:
            return blocked
        delta = np.array([dx, dy, dz], dtype=float)
        if not np.isfinite(delta).all():
            return {"ok": False, "error": "The requested movement is not a finite number."}
        if np.any(np.abs(delta) > self.increment_m + 1e-9):
            return {"ok": False, "error": f"Each movement is limited to {self.increment_m * 100:.1f} cm."}
        assert self.measured is not None and self.actual_pose is not None
        gripper_goal = self._gripper_goal(gripper)
        if gripper == "keep" and np.allclose(delta, 0.0):
            return {"ok": True}
        # The displacement is applied to the pose computed from the encoders.
        # Adding it to a previous target carries that target's error into this move.
        current = self.actual_pose
        desired = current.copy()
        desired[:3, 3] = current[:3, 3] + delta
        seed = joint_vector(self.measured)
        report = self._blank_report(delta, current[:3, 3], desired[:3, 3], self.measured)
        try:
            solution = self.kinematics.inverse(seed, desired, gripper_goal)
        except Exception as exc:
            return self._reject(report, f"Inverse kinematics failed: {exc}")
        achieved = self.kinematics.end_effector_pose(solution, gripper_goal)
        position_error = float(np.linalg.norm(achieved[:3, 3] - desired[:3, 3]))
        orientation_error = rotation_error_rad(achieved, desired)
        goal = {name: float(solution[index]) for index, name in enumerate(ARM_JOINTS)}
        goal[GRIPPER] = gripper_goal
        report["predicted_mm"] = _mm(achieved[:3, 3])
        report["predicted_delta_mm"] = _mm(achieved[:3, 3] - current[:3, 3])
        report["joints_ik"] = _round_joints(goal)
        report["orientation_change_deg"] = round(float(np.rad2deg(orientation_error)), 2)
        report["position_error_mm"] = round(position_error * 1000.0, 2)
        if position_error > POSITION_TOLERANCE_M:
            return self._reject(
                report,
                (
                    f"That position is unreachable. The solver missed it by {position_error * 1000:.0f} mm, "
                    "so no command was sent."
                ),
            )
        if orientation_error > ORIENTATION_TOLERANCE_RAD:
            return self._reject(
                report,
                (
                    "The gripper cannot keep its orientation for that step. "
                    "The SO-101 has five arm joints, so this direction was rejected."
                ),
            )
        crooked = self._translation_is_crooked(seed, solution, gripper_goal, delta)
        if crooked:
            return self._reject(report, crooked)
        started = self._start_joint_goal(goal, desired)
        if not started["ok"]:
            return self._reject(report, started["error"])
        self._line = {
            "start": current[:3, 3].copy(),
            "delta": delta.copy(),
            "pose": desired.copy(),
            "gripper": gripper_goal,
        }
        self._cart_speed = 0.0
        self._stall_ticks = 0
        self._prev_arm = None
        self._pending_actual = False
        distance = float(np.linalg.norm(delta))
        direction = delta / distance if distance > 1e-9 else np.zeros(3)
        predicted_delta = achieved[:3, 3] - current[:3, 3]
        along = float(np.dot(predicted_delta, direction)) if distance > 1e-9 else 0.0
        report["cross_axis_mm"] = round(float(np.linalg.norm(predicted_delta - along * direction)) * 1000.0, 2)
        report["source"] = "moving"
        report["explanation"] = (
            "Inverse kinematics matched the requested base-frame move. "
            "Actual XYZ is filled from the encoders when the joints arrive."
        )
        self._publish_report(report)
        return started

    def joint(self, name: str, position: float) -> dict:
        blocked = self._motion_blocked(required_mode="joint")
        if blocked:
            return blocked
        if name not in JOINTS:
            return {"ok": False, "error": "Unknown joint."}
        if not np.isfinite(position):
            return {"ok": False, "error": "The joint target is not a finite number."}
        assert self.measured is not None
        goal = dict(self.commanded or self.measured)
        goal[name] = float(position)
        return self._start_joint_goal(goal, None)

    def tick(self, dt: float | None = None) -> None:
        now = time.perf_counter()
        if dt is None:
            dt = now - self._last_tick
        dt = min(0.2, max(0.0, float(dt)))
        self._last_tick = now
        if not self.connected:
            return
        try:
            self._read()
        except Exception as exc:
            self.connected = False
            self.control_enabled = False
            self._cancel_motion()
            self.message = f"Lost the robot connection: {exc}"
            return
        self._settle_diagnostic()
        if self.estop_latched or not self.control_enabled or self.goal is None or self.commanded is None:
            return
        if self._line is not None and self._measured_left_the_line():
            self._mark_execution(
                "The measured joints left the requested line by more than 8 mm. "
                "The move was stopped and was not retried."
            )
            self.stop_motion()
            self.message = self.diagnostic["explanation"] if self.diagnostic else self.message
            return
        if self._line is not None:
            command, arrived, stalled = self._advance_cartesian(dt)
        else:
            command, arrived = self._advance_joints(dt)
            stalled = False
        if stalled:
            self._mark_execution(
                "The motors stopped following the joint target. The move was stopped and was not retried."
            )
            self.stop_motion()
            self.message = self.diagnostic["explanation"] if self.diagnostic else self.message
            return
        try:
            # The packet is one step from the last command. A lagging encoder keeps
            # that goal, so the motor still has an error to follow.
            self.commanded = self.arm.write(command)
        except Exception as exc:
            self.estop(f"A motor write failed, so motion was stopped: {exc}")
            return
        if arrived:
            self.goal = None
            self._clear_cartesian_progress()
            self._pending_actual = self.diagnostic is not None and self.diagnostic.get("source") == "moving"
            self.message = "Movement finished."

    def snapshot(self) -> dict:
        joints = {}
        joint_rad = {}
        for name in JOINTS:
            lower, upper = self.limits[name]
            measured = None if self.measured is None else self.measured[name]
            target = measured if self.commanded is None else self.commanded.get(name, measured)
            if self.goal is not None and name in self.goal:
                target = self.goal[name]
            error = None if measured is None or target is None else target - measured
            moving = bool(
                self.goal is not None
                and measured is not None
                and name in self.goal
                and abs(self.goal[name] - measured) > 0.4
            )
            joints[name] = {
                "measured": measured,
                "target": target,
                "min": lower,
                "max": upper,
                "moving": moving,
                "error": error,
            }
            if measured is not None:
                joint_rad[name] = (
                    gripper_norm_to_rad(measured)
                    if name == GRIPPER
                    else float(np.deg2rad(motor_to_urdf_deg(name, measured)))
                )
        return {
            "connected": self.connected,
            "estop": self.estop_latched,
            "mode": self.mode,
            "control_enabled": self.control_enabled,
            "torque_enabled": self.torque_enabled,
            "busy": self.goal is not None,
            "message": self.message,
            "joints": joints,
            "joint_rad": joint_rad,
            "actual_ee": _translation(self.actual_pose),
            "target_ee": _translation(self.target_pose),
            "increment_m": self.increment_m,
            "speed_deg_s": self.speed_deg_s,
            "min_height_m": self.min_height_m,
            "height_offset_m": self.height_offset_m,
            "lowest_m": None if self.lowest_m is None else self._desk_height(self.lowest_m),
            "diagnostic": self.diagnostic,
        }

    def _read(self) -> None:
        self.measured = self.arm.read()
        try:
            arm = joint_vector(self.measured)
            self.actual_pose = self.kinematics.end_effector_pose(arm, self.measured[GRIPPER])
            self.lowest_m = self.kinematics.lowest_point(arm, self.measured[GRIPPER])
        except Exception as exc:
            self.actual_pose = None
            self.lowest_m = None
            if self.control_enabled:
                self.estop(f"Kinematics failed, so motion was stopped: {exc}")
            else:
                self.message = f"Kinematics failed: {exc}"
            return
        if self.target_pose is None:
            self.target_pose = self.actual_pose.copy()

    def _latch_target_from_measurement(self) -> None:
        if self.measured is None:
            return
        self.target_pose = self.kinematics.end_effector_pose(
            joint_vector(self.measured), self.measured[GRIPPER]
        ).copy()

    def _motion_blocked(self, required_mode: str = "cartesian") -> dict | None:
        if self.estop_latched:
            return {"ok": False, "error": "Emergency stop is latched. Reconnect before moving."}
        if not self.connected:
            return {"ok": False, "error": "The arm is not connected."}
        if self.mode != required_mode or not self.control_enabled:
            return {"ok": False, "error": "Enable this control mode before moving."}
        if self.goal is not None:
            return {"ok": False, "error": "A movement is already in progress."}
        return None

    def _gripper_goal(self, gripper: str) -> float:
        assert self.measured is not None
        current = (self.commanded or self.measured)[GRIPPER]
        lower, upper = self.limits[GRIPPER]
        if gripper == "open":
            return min(upper, current + GRIPPER_NUDGE)
        if gripper == "close":
            return max(lower, current - GRIPPER_NUDGE)
        return float(np.clip(current, lower, upper))

    def _start_joint_goal(self, goal: dict[str, float], accepted_pose: np.ndarray | None) -> dict:
        assert self.measured is not None
        for name, value in goal.items():
            lower, upper = self.limits[name]
            if value < lower - 1e-6 or value > upper + 1e-6:
                unit = "open-units" if name == GRIPPER else "deg"
                return {
                    "ok": False,
                    "error": (
                        f"{name} would need {value:.1f} {unit}, outside {lower:.1f} to {upper:.1f}. "
                        "No command was sent."
                    ),
                }
        if self.commanded is None:
            self.commanded = dict(self.measured)
        rejection = self._path_is_unsafe(dict(self.measured), goal)
        if rejection:
            return {"ok": False, "error": rejection}
        self.goal = goal
        for name in JOINTS:
            self._velocity_cap[name] = 0.0
        if accepted_pose is not None:
            self.target_pose = accepted_pose.copy()
        self.message = "Moving."
        return {"ok": True}

    def _desk_height(self, model_z: float) -> float:
        return float(model_z) + self.height_offset_m

    def _path_is_unsafe(self, start: dict[str, float], goal: dict[str, float]) -> str | None:
        try:
            current_lowest = self._desk_height(
                self.kinematics.lowest_point(joint_vector(start), start[GRIPPER])
            )
        except Exception as exc:
            return f"The collision check failed, so the move was rejected: {exc}"
        # Already below the limit: allow a move that does not go any lower.
        floor = min(self.min_height_m, current_lowest)
        for sample in range(PATH_SAMPLES + 1):
            blend = sample / PATH_SAMPLES
            positions = {
                name: start[name] + blend * (goal[name] - start[name]) for name in JOINTS
            }
            arm = joint_vector(positions)
            try:
                lowest = self._desk_height(self.kinematics.lowest_point(arm, positions[GRIPPER]))
                collision = self.kinematics.self_collision(arm, positions[GRIPPER])
            except Exception as exc:
                return f"The collision check failed, so the move was rejected: {exc}"
            if lowest < floor - HEIGHT_MARGIN_M:
                if current_lowest < self.min_height_m - HEIGHT_MARGIN_M:
                    reason = (
                        f"That move would lower the arm to {lowest * 100:.1f} cm, "
                        f"below its current {current_lowest * 100:.1f} cm."
                    )
                else:
                    reason = (
                        f"Part of the arm would drop to {lowest * 100:.1f} cm, "
                        f"below the {self.min_height_m * 100:.1f} cm limit."
                    )
                return f"Rejected. {reason} No command was sent."
            if collision:
                return f"Rejected. The arm would collide with itself ({collision}). No command was sent."
        return None

    def _translation_is_crooked(
        self,
        start_deg: np.ndarray,
        solution_deg: np.ndarray,
        gripper_norm: float,
        delta: np.ndarray,
    ) -> str | None:
        distance = float(np.linalg.norm(delta))
        if distance < 1e-9:
            return None
        direction = delta / distance
        start_xyz = self.kinematics.end_effector_pose(start_deg, gripper_norm)[:3, 3]
        worst_lateral = 0.0
        along = 0.0
        for sample in range(PATH_SAMPLES + 1):
            blend = sample / PATH_SAMPLES
            arm = start_deg + blend * (solution_deg - start_deg)
            moved = self.kinematics.end_effector_pose(arm, gripper_norm)[:3, 3] - start_xyz
            along = float(np.dot(moved, direction))
            lateral = float(np.linalg.norm(moved - along * direction))
            worst_lateral = max(worst_lateral, lateral)
        if worst_lateral > AXIS_LATERAL_TOLERANCE_M:
            return (
                f"That step would slide the gripper {worst_lateral * 1000:.0f} mm sideways "
                "while following the key. No command was sent."
            )
        if along < AXIS_PROGRESS_FRACTION * distance:
            return (
                "The arm cannot move that far in a straight line in this direction. "
                "No command was sent."
            )
        return None

    def _advance_cartesian(self, dt: float) -> tuple[dict[str, float], bool, bool]:
        """Step the last command toward the Cartesian joint solution.

        The solution is seeded from the commanded joints, and each packet moves
        those joints by at most one step. The encoders may lag behind that command.
        """
        assert self.goal is not None and self.measured is not None and self.commanded is not None
        assert self._line is not None and self.actual_pose is not None
        self._cart_speed = min(self.speed_deg_s, self._cart_speed + ACCEL_DEG_S2 * dt)
        arm_budget = min(HARD_STEP_LIMIT, max(self._cart_speed * dt, 0.0))
        grip_budget = min(HARD_STEP_LIMIT, GRIPPER_SPEED * dt)
        gripper_goal = float(self._line["gripper"])
        position_error = float(np.linalg.norm(self._line["pose"][:3, 3] - self.actual_pose[:3, 3]))
        orientation_error = rotation_error_rad(self.actual_pose, self._line["pose"])
        measured_grip = abs(gripper_goal - self.measured[GRIPPER])
        arrived = (
            position_error <= CARTESIAN_DONE_M
            and orientation_error <= ORIENTATION_TOLERANCE_RAD
            and measured_grip <= COMMAND_DONE_GRIPPER
        )
        commanded_arm = joint_vector(self.commanded)
        try:
            solution = self.kinematics.inverse(commanded_arm, self._line["pose"], gripper_goal)
        except Exception:
            solution = commanded_arm
            self._stall_ticks = STALL_TICKS
        for index, name in enumerate(ARM_JOINTS):
            self.goal[name] = float(solution[index])
        self.goal[GRIPPER] = gripper_goal
        arm_remain = float(np.max(np.abs(solution - commanded_arm))) if len(solution) else 0.0
        grip_remain = abs(gripper_goal - self.commanded[GRIPPER])
        fraction = 1.0
        if arm_remain > 1e-6:
            fraction = min(fraction, arm_budget / arm_remain)
        if grip_remain > 1e-6:
            fraction = min(fraction, grip_budget / grip_remain)
        command = {}
        for name, goal in self.goal.items():
            value = self.commanded[name] + fraction * (goal - self.commanded[name])
            command[name] = value
            self.commanded[name] = value
        if self._prev_arm is None:
            self._prev_arm = np.array([position_error])
            self._stall_ticks = 0
        elif arrived or position_error < float(self._prev_arm[0]) - 0.001:
            # A millimetre of progress, whenever it arrives, resets the stall window.
            self._prev_arm = np.array([position_error])
            self._stall_ticks = 0
        else:
            self._stall_ticks += 1
        return command, arrived, self._stall_ticks >= STALL_TICKS

    def _advance_joints(self, dt: float) -> tuple[dict[str, float], bool]:
        assert self.goal is not None and self.commanded is not None
        command = {}
        arrived = True
        for name, goal in self.goal.items():
            remain = goal - self.commanded[name]
            tolerance = COMMAND_DONE_GRIPPER if name == GRIPPER else COMMAND_DONE_DEG
            if abs(remain) <= tolerance:
                command[name] = goal
                self.commanded[name] = goal
                self._velocity_cap[name] = 0.0
                continue
            arrived = False
            accel = GRIPPER_ACCEL if name == GRIPPER else ACCEL_DEG_S2
            speed = GRIPPER_SPEED if name == GRIPPER else self.speed_deg_s
            self._velocity_cap[name] = min(speed, self._velocity_cap[name] + accel * dt)
            step_limit = min(self._velocity_cap[name] * dt, HARD_STEP_LIMIT)
            step = float(np.clip(remain, -step_limit, step_limit))
            command[name] = self.commanded[name] + step
            self.commanded[name] = command[name]
        return command, arrived

    def _blank_report(
        self,
        delta: np.ndarray,
        start: np.ndarray,
        target: np.ndarray,
        measured: dict[str, float],
    ) -> dict:
        return {
            "source": "rejected",
            "explanation": "",
            "requested_mm": _mm(delta),
            "start_mm": _mm(start),
            "target_mm": _mm(target),
            "predicted_mm": None,
            "predicted_delta_mm": None,
            "actual_mm": None,
            "actual_delta_mm": None,
            "joints_before": _round_joints(measured),
            "joints_ik": None,
            "joints_after": None,
            "orientation_change_deg": None,
            "position_error_mm": None,
            "cross_axis_mm": None,
            "execution_error_mm": None,
        }

    def _reject(self, report: dict, error: str) -> dict:
        report["source"] = "rejected"
        report["explanation"] = f"{error} No motor command was sent."
        self._publish_report(report)
        return {"ok": False, "error": error}

    def _publish_report(self, report: dict) -> None:
        self.diagnostic = report
        LOGGER.info(
            "cartesian %s requested %s predicted %s actual %s",
            report.get("source"),
            report.get("requested_mm"),
            report.get("predicted_delta_mm"),
            report.get("actual_delta_mm"),
        )

    def _settle_diagnostic(self) -> None:
        if not self._pending_actual or self.measured is None or self.actual_pose is None or self.diagnostic is None:
            return
        self._pending_actual = False
        self._latch_target_from_measurement()
        report = self.diagnostic
        actual = self.actual_pose[:3, 3]
        start = np.array(
            [report["start_mm"]["x"], report["start_mm"]["y"], report["start_mm"]["z"]], dtype=float
        ) / 1000.0
        predicted = report.get("predicted_mm")
        report["joints_after"] = _round_joints(self.measured)
        report["actual_mm"] = _mm(actual)
        report["actual_delta_mm"] = _mm(actual - start)
        if predicted is None:
            report["source"] = "execution"
            report["explanation"] = "The move ended without a predicted pose."
        else:
            predicted_xyz = np.array([predicted["x"], predicted["y"], predicted["z"]], dtype=float) / 1000.0
            execution_error = float(np.linalg.norm(actual - predicted_xyz))
            report["execution_error_mm"] = round(execution_error * 1000.0, 2)
            if execution_error > POSITION_TOLERANCE_M:
                report["source"] = "execution"
                report["explanation"] = (
                    "The joint target matches the request, but the encoders did not reach it. "
                    "This is motor tracking, not the coordinate frame."
                )
            else:
                report["source"] = "match"
                report["explanation"] = (
                    "Requested, predicted, and encoder forward kinematics agree in the robot base. "
                    "If the physical gripper still slides off that axis, the URDF does not match "
                    "this arm's motor zeros or joint directions. The calibration file was not changed."
                )
        self._publish_report(report)

    def _mark_execution(self, explanation: str) -> None:
        if self.diagnostic is None:
            return
        self.diagnostic["source"] = "execution"
        self.diagnostic["explanation"] = explanation
        if self.actual_pose is not None and self.measured is not None:
            start = np.array(
                [
                    self.diagnostic["start_mm"]["x"],
                    self.diagnostic["start_mm"]["y"],
                    self.diagnostic["start_mm"]["z"],
                ],
                dtype=float,
            ) / 1000.0
            self.diagnostic["actual_mm"] = _mm(self.actual_pose[:3, 3])
            self.diagnostic["actual_delta_mm"] = _mm(self.actual_pose[:3, 3] - start)
            self.diagnostic["joints_after"] = _round_joints(self.measured)
            predicted = self.diagnostic.get("predicted_mm")
            if predicted is not None:
                predicted_xyz = np.array([predicted["x"], predicted["y"], predicted["z"]], dtype=float) / 1000.0
                execution_error = float(np.linalg.norm(self.actual_pose[:3, 3] - predicted_xyz))
                self.diagnostic["execution_error_mm"] = round(execution_error * 1000.0, 2)
        self._pending_actual = False
        self._publish_report(self.diagnostic)

    def _measured_left_the_line(self) -> bool:
        if self._line is None or self.actual_pose is None:
            return False
        delta = self._line["delta"]
        distance = float(np.linalg.norm(delta))
        if distance < 1e-9:
            return False
        direction = delta / distance
        moved = self.actual_pose[:3, 3] - self._line["start"]
        along = float(np.dot(moved, direction))
        lateral = float(np.linalg.norm(moved - along * direction))
        return lateral > EXECUTION_LATERAL_M

    def _clear_cartesian_progress(self) -> None:
        self._line = None
        self._cart_speed = 0.0
        self._stall_ticks = 0
        self._prev_arm = None

    def _cancel_motion(self) -> None:
        self.goal = None
        self._clear_cartesian_progress()
        self._pending_actual = False
        for name in JOINTS:
            self._velocity_cap[name] = 0.0


def _mm(vector: np.ndarray) -> dict[str, float]:
    return {
        "x": round(float(vector[0]) * 1000.0, 2),
        "y": round(float(vector[1]) * 1000.0, 2),
        "z": round(float(vector[2]) * 1000.0, 2),
    }


def _round_joints(positions: dict[str, float]) -> dict[str, float]:
    return {name: round(float(positions[name]), 2) for name in JOINTS if name in positions}


def _translation(pose: np.ndarray | None, z_offset: float = 0.0) -> dict[str, float] | None:
    if pose is None:
        return None
    return {"x": float(pose[0, 3]), "y": float(pose[1, 3]), "z": float(pose[2, 3]) + z_offset}
