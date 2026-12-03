import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from so101_dashboard.controller import DashboardController
from so101_dashboard.kinematics import (
    JOINT_OFFSET_DEG,
    JOINT_SIGN,
    SO101Kinematics,
    TARGET_FRAME,
    gripper_norm_to_rad,
    joint_vector,
    motor_to_urdf_deg,
    urdf_to_motor_deg,
)
from so101_dashboard.limits import (
    ARM_JOINTS,
    CALIBRATION_MARGIN_DEG,
    HARD_STEP_LIMIT,
    JOINTS,
    calibration_degree_limits,
    default_calibration_path,
    effective_limits,
    limit_step,
)

CALIBRATION = default_calibration_path()
MID_POSE = {
    "shoulder_pan": -18.55,
    "shoulder_lift": 5.1,
    "elbow_flex": 0.6,
    "wrist_flex": 76.2,
    "wrist_roll": 0.0,
    "gripper": 20.0,
}


class FakeArm:
    def __init__(self, pose: dict[str, float] | None = None):
        self.pose = dict(pose or MID_POSE)
        self.writes: list[dict[str, float]] = []
        self.torque = False
        self.connected = False

    def connect(self) -> None:
        self.connected = True
        self.write(self.read())

    def read(self) -> dict[str, float]:
        return dict(self.pose)

    def write(self, goals: dict[str, float], sync: bool = False) -> dict[str, float]:
        self.writes.append(dict(goals))
        self.pose.update(goals)
        return dict(goals)

    def enable_torque(self) -> None:
        self.torque = True

    def disable_torque(self) -> None:
        self.torque = False

    def disconnect(self) -> None:
        self.connected = False


class SafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kinematics = SO101Kinematics()
        cls.limits = effective_limits(CALIBRATION)

    def make_controller(self, pose: dict[str, float] | None = None) -> tuple[DashboardController, FakeArm]:
        arm = FakeArm(pose)
        controller = DashboardController(arm, CALIBRATION, self.kinematics)
        return controller, arm

    def test_limits_follow_the_calibration_file(self) -> None:
        calibration = json.loads(CALIBRATION.read_text())
        for name in ARM_JOINTS:
            entry = calibration[name]
            lower, upper = calibration_degree_limits(int(entry["range_min"]), int(entry["range_max"]))
            self.assertEqual(
                self.limits[name],
                (lower + CALIBRATION_MARGIN_DEG, upper - CALIBRATION_MARGIN_DEG),
            )
        self.assertEqual(self.limits["gripper"], (0.0, 100.0))

    def test_connect_does_not_enable_torque_or_change_pose(self) -> None:
        controller, arm = self.make_controller()
        before = arm.read()
        result = controller.connect()
        self.assertTrue(result["ok"])
        self.assertEqual(controller.mode, "monitor")
        self.assertFalse(controller.control_enabled)
        self.assertFalse(arm.torque)
        self.assertEqual(arm.pose, before)
        self.assertTrue(arm.writes)
        self.assertEqual(arm.writes[-1], before)

    def test_motion_is_rejected_until_control_is_enabled(self) -> None:
        controller, arm = self.make_controller()
        controller.connect()
        writes = len(arm.writes)
        result = controller.cartesian(0.01, 0.0, 0.0, "keep")
        self.assertFalse(result["ok"])
        self.assertEqual(len(arm.writes), writes)

    def test_cartesian_step_matches_the_requested_axis(self) -> None:
        controller, arm = self.make_controller()
        controller.connect()
        controller.update_settings(0.01, 15.0, 0.0)
        controller.set_mode("cartesian")
        for axis, command in enumerate(((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))):
            start = controller.actual_pose.copy()
            result = controller.cartesian(*command, "keep")
            self.assertTrue(result["ok"], result.get("error"))
            for _ in range(40):
                controller.tick(0.1)
                if not controller.goal:
                    break
            controller.tick(0.1)
            self.assertIsNone(controller.goal)
            moved = controller.actual_pose[:3, 3] - start[:3, 3]
            self.assertGreater(moved[axis], 0.007, command)
            for other in range(3):
                if other != axis:
                    self.assertLess(abs(moved[other]), 0.004, command)

    def test_cartesian_path_does_not_swing_sideways(self) -> None:
        pose = dict(MID_POSE)
        pose.update({"shoulder_pan": 0.0, "shoulder_lift": 40.0, "elbow_flex": 40.0, "wrist_flex": 70.0})
        controller, _arm = self.make_controller(pose)
        controller.connect()
        controller.update_settings(0.01, 8.0, -0.05)
        controller.set_mode("cartesian")
        start = controller.actual_pose[:3, 3].copy()
        result = controller.cartesian(0.0, 0.0, 0.01, "keep")
        self.assertTrue(result["ok"], result.get("error"))
        worst = 0.0
        for _ in range(40):
            controller.tick(0.1)
            moved = controller.actual_pose[:3, 3] - start
            worst = max(worst, float(np.linalg.norm(moved[:2])))
            if controller.goal is None:
                break
        controller.tick(0.1)
        moved = controller.actual_pose[:3, 3] - start
        worst = max(worst, float(np.linalg.norm(moved[:2])))
        self.assertIsNone(controller.goal)
        self.assertLess(worst, 0.003)
        self.assertGreater(controller.actual_pose[2, 3] - start[2], 0.007)

    def test_rising_from_below_the_limit_is_allowed(self) -> None:
        pose = dict(MID_POSE)
        pose.update({"shoulder_pan": 0.0, "shoulder_lift": 40.0, "elbow_flex": 40.0, "wrist_flex": 60.0})
        controller, arm = self.make_controller(pose)
        controller.connect()
        controller.update_settings(0.01, 15.0, 0.05, 0.0)
        controller.set_mode("cartesian")
        result = controller.cartesian(0.0, 0.0, 0.01, "keep")
        self.assertTrue(result["ok"], result.get("error"))

    def test_descending_below_the_current_height_is_rejected(self) -> None:
        pose = dict(MID_POSE)
        pose.update({"shoulder_pan": 0.0, "shoulder_lift": 40.0, "elbow_flex": 40.0, "wrist_flex": 60.0})
        controller, arm = self.make_controller(pose)
        controller.connect()
        controller.update_settings(0.01, 15.0, 0.05, 0.0)
        controller.set_mode("cartesian")
        writes = len(arm.writes)
        result = controller.cartesian(0.0, 0.0, -0.01, "keep")
        self.assertFalse(result["ok"], result.get("error"))
        self.assertIn("lower", result["error"])
        self.assertEqual(len(arm.writes), writes)

    def test_busy_clears_without_waiting_for_the_motor_echo(self) -> None:
        controller, arm = self.make_controller()

        def echo_present(goals: dict[str, float], sync: bool = False) -> dict[str, float]:
            arm.writes.append(dict(goals))
            if sync:
                arm.pose.update(goals)
            return dict(goals)

        arm.write = echo_present  # type: ignore[method-assign]
        controller.connect()
        controller.update_settings(0.01, 15.0, -0.05)
        controller.set_mode("cartesian")
        self.assertTrue(controller.cartesian(0.0, 0.0, 0.01, "keep")["ok"])
        for _ in range(30):
            controller.tick(0.1)
            if controller.goal is None:
                break
        self.assertIsNone(controller.goal)
        self.assertFalse(controller.estop_latched)
        self.assertFalse(controller.snapshot()["busy"])

    def test_step_cap_follows_the_last_command(self) -> None:
        previous = {"shoulder_pan": 97.0, "gripper": 10.0}
        requested = {"shoulder_pan": 77.0, "gripper": 40.0}
        stepped = limit_step(previous, requested)
        self.assertAlmostEqual(stepped["shoulder_pan"], 95.0)
        self.assertAlmostEqual(stepped["gripper"], 12.0)

    def test_twenty_degree_move_is_accepted_and_played_in_steps(self) -> None:
        pose = dict(MID_POSE)
        pose["shoulder_pan"] = 0.0
        controller, arm = self.make_controller(pose)

        def lag(goals: dict[str, float], sync: bool = False) -> dict[str, float]:
            arm.writes.append(dict(goals))
            if sync:
                arm.pose.update(goals)
            return dict(goals)

        arm.write = lag  # type: ignore[method-assign]
        controller.connect()
        controller.update_settings(0.01, 15.0, -0.05)
        controller.set_mode("joint")
        before = len(arm.writes)
        result = controller.joint("shoulder_pan", 20.0)
        self.assertTrue(result["ok"], result.get("error"))
        for _ in range(60):
            controller.tick(0.1)
            if controller.goal is None:
                break
        motion = arm.writes[before:]
        self.assertGreater(len(motion), 1)
        previous = arm.writes[before - 1]["shoulder_pan"]
        for sample in motion:
            current = sample["shoulder_pan"]
            self.assertLessEqual(abs(current - previous), HARD_STEP_LIMIT + 1e-6)
            previous = current
        self.assertAlmostEqual(motion[-1]["shoulder_pan"], 20.0, delta=0.3)
        self.assertEqual(arm.pose["shoulder_pan"], 0.0)
        self.assertFalse(controller.estop_latched)
        self.assertIsNone(controller.goal)

    def test_set_model_zero_stores_the_current_pose(self) -> None:
        controller, arm = self.make_controller()
        controller.connect()
        original = dict(JOINT_OFFSET_DEG)
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "joint_zero.json"
                with patch("so101_dashboard.kinematics.ZERO_PATH", path):
                    result = controller.set_model_zero()
                self.assertTrue(result["ok"], result.get("error"))
                saved = json.loads(path.read_text())
            for name in ARM_JOINTS:
                self.assertEqual(JOINT_OFFSET_DEG[name], arm.pose[name])
                self.assertEqual(motor_to_urdf_deg(name, arm.pose[name]), 0.0)
                self.assertEqual(saved["offset_deg"][name], arm.pose[name])
            self.assertFalse(arm.torque)
            self.assertEqual(len(arm.writes), 1)
        finally:
            JOINT_OFFSET_DEG.update(original)

    def test_joint_command_outside_the_limit_is_rejected(self) -> None:
        controller, arm = self.make_controller()
        controller.connect()
        controller.set_mode("joint")
        writes = len(arm.writes)
        result = controller.joint("shoulder_pan", controller.limits["shoulder_pan"][1] + 1.0)
        self.assertFalse(result["ok"])
        self.assertEqual(len(arm.writes), writes)

    def test_emergency_stop_cancels_motion_and_requires_reconnect(self) -> None:
        controller, arm = self.make_controller()
        controller.connect()
        controller.update_settings(0.01, 15.0, -0.02)
        controller.set_mode("cartesian")
        self.assertTrue(controller.cartesian(0.0, 0.0, 0.01, "keep")["ok"])
        writes = len(arm.writes)
        controller.estop()
        controller.tick(0.1)
        self.assertFalse(arm.torque)
        self.assertTrue(controller.estop_latched)
        self.assertEqual(len(arm.writes), writes)
        rejected = controller.cartesian(0.0, 0.0, 0.01, "keep")
        self.assertFalse(rejected["ok"])
        controller.reconnect()
        self.assertFalse(controller.estop_latched)
        self.assertEqual(controller.mode, "monitor")
        self.assertFalse(arm.torque)

    def test_oversized_increment_is_rejected(self) -> None:
        controller, _arm = self.make_controller()
        controller.connect()
        controller.set_mode("cartesian")
        result = controller.cartesian(0.02, 0.0, 0.0, "keep")
        self.assertFalse(result["ok"])

    def test_motor_and_urdf_angles_round_trip(self) -> None:
        offsets = {name: float(10 + index) for index, name in enumerate(ARM_JOINTS)}
        signs = {name: 1 for name in ARM_JOINTS}
        signs["wrist_flex"] = -1
        with patch.dict(JOINT_OFFSET_DEG, offsets), patch.dict(JOINT_SIGN, signs):
            for name in ARM_JOINTS:
                self.assertEqual(motor_to_urdf_deg(name, offsets[name]), 0.0)
                motor = offsets[name] + 12.0
                self.assertAlmostEqual(urdf_to_motor_deg(name, motor_to_urdf_deg(name, motor)), motor)
                self.assertAlmostEqual(
                    motor_to_urdf_deg(name, urdf_to_motor_deg(name, -7.0)),
                    -7.0,
                )

    def test_forward_kinematics_uses_the_joint_offset_and_sign(self) -> None:
        offsets = {name: 15.0 for name in ARM_JOINTS}
        signs = {name: 1 for name in ARM_JOINTS}
        signs["elbow_flex"] = -1
        motors = np.array([15.0, 15.0, 5.0, 15.0, 15.0])
        with patch.dict(JOINT_OFFSET_DEG, offsets), patch.dict(JOINT_SIGN, signs):
            through_motors = self.kinematics.end_effector_pose(motors, 0.0)
        self.kinematics.model.forward_kinematics(np.array([0.0, 0.0, 10.0, 0.0, 0.0]))
        self.kinematics.model.robot.set_joint("gripper", gripper_norm_to_rad(0.0))
        self.kinematics.model.robot.update_kinematics()
        direct = np.array(self.kinematics.model.robot.get_T_world_frame(TARGET_FRAME), dtype=float)
        self.assertLess(np.linalg.norm(through_motors - direct), 1e-8)

    def test_solver_round_trip_on_the_official_model(self) -> None:
        pose = joint_vector(MID_POSE)
        current = self.kinematics.end_effector_pose(pose, MID_POSE["gripper"])
        desired = current.copy()
        desired[0, 3] += 0.01
        solution = self.kinematics.inverse(pose, desired, MID_POSE["gripper"])
        achieved = self.kinematics.end_effector_pose(solution, MID_POSE["gripper"])
        self.assertLess(np.linalg.norm(achieved[:3, 3] - desired[:3, 3]), 0.005)
        for name, value in zip(JOINTS, list(solution) + [MID_POSE["gripper"]], strict=True):
            lower, upper = self.limits[name]
            self.assertGreaterEqual(value, lower - 1e-6)
            self.assertLessEqual(value, upper + 1e-6)


# These configurations stay inside this arm's calibrated limits. The test never
# opens the serial port; a fake arm only echoes the joint command.
ACCURACY_POSES = {
    "mid": MID_POSE,
    "desk": {
        "shoulder_pan": 0.0,
        "shoulder_lift": 40.0,
        "elbow_flex": 40.0,
        "wrist_flex": 70.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    },
    "raised": {
        "shoulder_pan": 0.0,
        "shoulder_lift": -20.0,
        "elbow_flex": 20.0,
        "wrist_flex": 60.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    },
    "side": {
        "shoulder_pan": -30.0,
        "shoulder_lift": 10.0,
        "elbow_flex": 30.0,
        "wrist_flex": 80.0,
        "wrist_roll": -40.0,
        "gripper": 20.0,
    },
}
ACCURACY_DELTAS = {
    "X+": (0.01, 0.0, 0.0),
    "X-": (-0.01, 0.0, 0.0),
    "Y+": (0.0, 0.01, 0.0),
    "Y-": (0.0, -0.01, 0.0),
    "Z+": (0.0, 0.0, 0.01),
    "Z-": (0.0, 0.0, -0.01),
}


class CartesianAccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kinematics = SO101Kinematics()

    def make_controller(self, pose: dict[str, float] | None = None) -> tuple[DashboardController, FakeArm]:
        arm = FakeArm(pose)
        return DashboardController(arm, CALIBRATION, self.kinematics), arm

    def test_each_axis_is_independent_in_simulation(self) -> None:
        for pose_name, pose in ACCURACY_POSES.items():
            for axis_name, command in ACCURACY_DELTAS.items():
                with self.subTest(pose=pose_name, axis=axis_name):
                    controller, _arm = self.make_controller(pose)
                    controller.connect()
                    controller.update_settings(0.01, 15.0, -0.05, 0.0)
                    controller.set_mode("cartesian")
                    start = controller.actual_pose[:3, 3].copy()
                    result = controller.cartesian(*command, "keep")
                    report = controller.diagnostic
                    self.assertIsNotNone(report)
                    if not result["ok"]:
                        self.assertEqual(report["source"], "rejected")
                        self.assertIsNone(controller.goal)
                        continue
                    for _ in range(50):
                        controller.tick(0.1)
                        if controller.goal is None:
                            break
                    controller.tick(0.1)
                    self.assertIsNone(controller.goal)
                    self.assertEqual(controller.diagnostic["source"], "match", controller.diagnostic)
                    moved = (controller.actual_pose[:3, 3] - start) * 1000.0
                    axis = int(np.argmax(np.abs(command)))
                    sign = 1.0 if command[axis] > 0 else -1.0
                    self.assertGreater(sign * moved[axis], 7.0, moved)
                    for other in range(3):
                        if other != axis:
                            self.assertLess(abs(moved[other]), 3.0, moved)
                    predicted = controller.diagnostic["predicted_delta_mm"]
                    self.assertLess(abs(predicted["x"] - moved[0]), 3.0)
                    self.assertLess(abs(predicted["y"] - moved[1]), 3.0)
                    self.assertLess(abs(predicted["z"] - moved[2]), 3.0)

    def test_sideways_translation_is_rejected_when_the_arm_cannot_hold_a_line(self) -> None:
        pose = ACCURACY_POSES["desk"]
        controller, arm = self.make_controller(pose)
        controller.connect()
        controller.update_settings(0.01, 15.0, -0.05, 0.0)
        controller.set_mode("cartesian")
        writes = len(arm.writes)
        result = controller.cartesian(0.0, 0.01, 0.0, "keep")
        self.assertFalse(result["ok"], result.get("error"))
        self.assertEqual(len(arm.writes), writes)
        self.assertEqual(controller.diagnostic["source"], "rejected")
        self.assertEqual(controller.diagnostic["requested_mm"]["y"], 10.0)


if __name__ == "__main__":
    unittest.main()
