"""Tests for the Astra client: a scripted stand-in for Astra does the task in MuJoCo. No key, robot or camera."""
import argparse
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import astra_so101_client as astra
from check_joint_direction import nudge
from motor_turns import clear_turn_counts
from so101_sim.scene import CameraParams, camera_matrices, project


def waypoint(x, y, z, gripper, roll, down=85):
    return dict(x=x, y=y, z=z, down=down, roll=roll, gripper=gripper)


class FakeBus:
    def __init__(self, stored, saved):
        self.stored, self.saved, self.events = stored, saved, []

    is_calibrated = property(lambda self: self.stored == self.saved)

    def connect(self): self.events.append("connect")
    def read_calibration(self): return self.stored
    def disable_torque(self): self.events.append("limp")

    def write_calibration(self, calibration):
        self.events.append("write")
        self.stored = calibration


class StartUpTest(unittest.TestCase):
    """The motors get the file's calibration back, and LeRobot's own recalibration is never offered."""

    def open(self, matching, move):
        entry = lambda offset: {name: SimpleNamespace(homing_offset=offset, range_min=0, range_max=1) for name in astra.JOINTS}
        saved = entry(5)
        bus = FakeBus(saved if matching else entry(9), saved)
        robot = mock.Mock(bus=bus, calibration=saved, cameras={})
        robot.configure.side_effect = lambda: bus.events.append("torque on")
        with mock.patch("lerobot.robots.so_follower.SO101Follower", return_value=robot), \
                mock.patch("teleop_practice.hold_in_place", side_effect=lambda r: bus.events.append("hold")), \
                mock.patch("builtins.input", side_effect=lambda text: bus.events.append("ask")):
            astra.RealArm(move=move)
        robot.connect.assert_not_called()
        robot.calibrate.assert_not_called()
        return bus.events

    def test_mismatch_is_restored_from_the_file_after_asking(self):
        self.assertEqual(self.open(False, True), ["connect", "ask", "limp", "write", "ask", "hold", "torque on"])

    def test_dry_run_never_switches_torque_on(self):
        self.assertEqual(self.open(True, False), ["connect"])


class TurningMotor:
    """One simulated motor. ``direction`` -1 turns away from its goal."""

    def __init__(self, direction, speed=3.0):
        self.position = self.goal = 0.0
        self.direction, self.speed, self.on = direction, speed, False

    def sync_read(self, *_, **__):
        if self.on:
            self.position += self.direction * float(np.clip(self.goal - self.position, -self.speed, self.speed))
        return {name: self.position if name == "wrist_roll" else 0.0 for name in astra.JOINTS}

    def sync_write(self, _, goals):
        self.goal = goals.get("wrist_roll", self.goal)

    def enable_torque(self, *_): self.on = True
    def disable_torque(self, *_): self.on = False


class CountingMotor(TurningMotor):
    """A healthy motor that remembers a whole turn made by hand, as the STS3215 does."""

    def __init__(self, turns):
        super().__init__(1, speed=10)
        self.turns = turns
        self.motors = {"wrist_roll": SimpleNamespace(id=5)}
        self._connected_bus = mock.Mock()
        self._connected_bus.reset_turn_count.side_effect = self.reset

    def reset(self, ids, retries=0):
        self.turns = 0
        return {}

    def read(self, *_, **__): return int(self.on)

    def sync_read(self, *_, **__):
        if self.on:
            self.position += float(np.clip(self.goal - (self.position + 360 * self.turns), -self.speed, self.speed))
        return {"wrist_roll": self.position}


class TurnCountTest(unittest.TestCase):
    def test_a_hidden_turn_looks_like_a_reversed_motor_until_cleared(self):
        motor = CountingMotor(turns=1)
        self.assertEqual(nudge(motor, "wrist_roll", 5.0, seconds=0.02)[0], "AWAY")
        motor.position = 0.0
        clear_turn_counts(motor)
        for step in (5.0, -5.0):
            self.assertEqual(nudge(motor, "wrist_roll", step, seconds=0.02)[0], "towards")

    def test_refuses_with_torque_on_and_reports_failures(self):
        motor = CountingMotor(turns=1)
        motor.on = True
        with self.assertRaisesRegex(RuntimeError, "torque off"):
            clear_turn_counts(motor)
        motor.on = False
        motor._connected_bus.reset_turn_count.side_effect = lambda ids, retries=0: {5: "timeout"}
        with self.assertRaisesRegex(RuntimeError, "12V"):
            clear_turn_counts(motor)


class RecorderTest(unittest.TestCase):
    def test_video_keeps_real_time_and_survives_missed_frames(self):
        calls = []

        def read_latest():
            calls.append(1)
            if len(calls) % 5 == 0:
                raise TimeoutError("no new frame")
            return np.full((672, 800, 3), len(calls) % 255, np.uint8)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "side_camera.mp4"
            recorder = astra.Recorder(SimpleNamespace(read_latest=read_latest), path)
            time.sleep(2)
            recorder.save()
            video = cv2.VideoCapture(str(path))
            seconds = video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)
            self.assertAlmostEqual(seconds, 2, delta=0.3)
            self.assertEqual(video.read()[1].shape, (672, 800, 3))
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["side_camera.mp4"])


class RunawayTest(unittest.TestCase):
    def arm(self, motor):
        arm = astra.RealArm.__new__(astra.RealArm)
        arm.robot = mock.Mock(bus=motor)
        arm.robot.send_action.side_effect = lambda action: motor.sync_write("", {"wrist_roll": action["wrist_roll.pos"]})
        motor.on = True
        return arm

    def test_a_motor_turning_the_wrong_way_is_cut_off(self):
        motor = TurningMotor(-1, speed=10)
        arm = self.arm(motor)
        with self.assertRaisesRegex(astra.Fault, "wrist_roll"):
            for k in range(60):
                arm.send([0, 0, 0, 0, k, 0])
        self.assertFalse(motor.on)
        self.assertLess(abs(motor.position), 25)

    def test_a_healthy_motor_is_left_alone(self):
        motor = TurningMotor(1)
        arm = self.arm(motor)
        for k in range(60):
            arm.send([0, 0, 0, 0, k, 0])
        self.assertTrue(motor.on)

    def test_direction_check_tells_them_apart(self):
        for direction, expected in ((1, "towards"), (-1, "AWAY"), (0, "barely moved")):
            motor = TurningMotor(direction)
            self.assertEqual(nudge(motor, "wrist_roll", 5.0, seconds=0.02)[0], expected)
            self.assertFalse(motor.on)


class AstraClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.projection = astra.sim_projection(*camera_matrices(CameraParams.load()))

    def setUp(self):
        self.arm = astra.SimArm(0)
        env = self.arm.env
        limits = np.c_[env.joint_map.to_lerobot(env.ctrl_low), env.joint_map.to_lerobot(env.ctrl_high)]
        self.kin = astra.Kinematics(env.joint_map, limits)

    def run_with(self, ask, looks=12):
        args = argparse.Namespace(sim=True, dry_run=False, auto=True, looks=looks)
        with tempfile.TemporaryDirectory() as folder:
            return astra.run(args, self.arm, self.kin, self.projection, 0.0, ask, astra.SIM_TASK, Path(folder))

    def test_scripted_replies_pick_and_place_the_tin(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                self.arm.env.reset(seed)
                self.pick_and_place()

    def pick_and_place(self):
        env = self.arm.env
        jar, book = env.data.xpos[env.jar_body] * 100, env.data.xpos[env.book_body] * 100
        stages, seen = [], []

        def ask(system, turns):
            seen.append(turns[-1]["text"])
            roll = self.kin.pose(self.arm.read())["roll"]
            if not stages:
                middle = (jar[:2] + book[:2]) / 2
                stages.extend([
                    [waypoint(*jar[:2], 8, 40, roll)],
                    [waypoint(*jar[:2], 0.8, 0, roll), waypoint(*jar[:2], 9, 0, roll)],
                    [waypoint(*middle, 9, 0, roll), waypoint(*book[:2], 9, 0, roll)],
                    [waypoint(*book[:2], 3.4, 40, roll), waypoint(*book[:2], 10, 40, roll)],
                    []])
            moves = stages.pop(0)
            return dict(scene="", holding_tin="unsure", plan="", done=not moves, waypoints=moves)

        self.assertTrue(self.run_with(ask))
        self.assertIn("stopped on something", seen[2])
        self.assertFalse([text for text in seen if "NOT played" in text])
        for _ in range(45):
            self.arm.send(self.arm.read())
        self.assertTrue(env.success(), env.metrics())

    def test_unsafe_waypoints_are_refused_and_reported(self):
        seen = []
        bad = [(20, 0, -5), (52, 0, 10), (22, 0, 60)]

        def ask(system, turns):
            seen.append(turns[-1]["text"])
            moves = [waypoint(*bad[len(seen) - 1], 40, 19)] if len(seen) <= len(bad) else []
            return dict(scene="", holding_tin="no", plan="", done=not moves, waypoints=moves)

        self.assertTrue(self.run_with(ask))
        self.assertEqual([("NOT played" in text) for text in seen], [False, True, True, True])

    def test_table_and_reach_checks_apply_to_short_moves(self):
        start = self.kin.solve((25, 0, 3), 85, self.arm.read()[4], 40, self.arm.read())
        roll = self.kin.pose(start)["roll"]
        with self.assertRaisesRegex(astra.Refused, "table"):
            astra.plan_waypoint(self.kin, start, waypoint(25, 0, -2, 40, roll), 0.0, start[4])
        far = self.kin.solve((40, 0, 5), 30, self.arm.read()[4], 40, self.arm.read())
        with self.assertRaisesRegex(astra.Refused, "cannot reach|swing suddenly"):
            astra.plan_waypoint(self.kin, far, waypoint(51, 0, 5, 40, roll, 30), 0.0, far[4])

    def test_grip_point_does_not_move_with_the_jaws(self):
        joints = self.arm.read()
        closed, opened = (self.kin.pose(np.r_[joints[:5], g]) for g in (0, 60))
        self.assertAlmostEqual(closed["x"], opened["x"])
        self.assertAlmostEqual(closed["z"], opened["z"])

    def test_three_failed_replies_stop_the_run(self):
        calls = []

        def ask(system, turns):
            calls.append(1)
            raise ValueError("no text")

        self.assertFalse(self.run_with(ask))
        self.assertEqual(len(calls), 3)

    def test_projection_matches_the_sim_camera(self):
        points = np.array([[0.2, 0.0, 0.0], [0.3, 0.1, 0.05], [0.25, -0.1, 0.1]])
        uvw = np.c_[points * 100, np.ones(3)] @ self.projection.T
        np.testing.assert_allclose(uvw[:, :2] / uvw[:, 2:], project(CameraParams.load(), points), atol=1e-6)

    def test_camera_fit_recovers_the_camera_from_noisy_clicks(self):
        rng = np.random.default_rng(0)
        points = np.c_[rng.uniform(15, 32, 10), rng.uniform(-15, 15, 10), np.r_[np.zeros(4), rng.uniform(3, 15, 6)]]

        def pixels(matrix, xyz):
            uvw = np.c_[xyz, np.ones(len(xyz))] @ matrix.T
            return uvw[:, :2] / uvw[:, 2:]

        fitted, error = astra.fit_camera(points, pixels(self.projection, points) + rng.normal(0, 2, (10, 2)), (640, 360))
        self.assertLess(error, 5)
        check = np.array([[20.0, 5, 0], [28, -8, 0], [24, 0, 6]])
        self.assertLess(np.abs(pixels(fitted, check) - pixels(self.projection, check)).max(), 10)

    def test_response_parsing(self):
        good = {"status": "completed", "output": [{"type": "reasoning"}, {"type": "message", "content": [
            {"type": "output_text", "text": '{"waypoints": [1, 2, 3, 4, 5, 6]}'}]}]}
        self.assertEqual(len(astra.parse_response(good)["waypoints"]), astra.MAX_WAYPOINTS)
        with self.assertRaises(ValueError):
            astra.parse_response({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}})

    def test_bad_key_is_refused_before_any_network_call(self):
        for key in ("click the gripper's tip.", "sk-abc def"):
            with mock.patch.dict("os.environ", OPENAI_API_KEY=key), mock.patch("urllib.request.urlopen") as opened:
                with self.assertRaisesRegex(SystemExit, "not an OpenAI key"):
                    astra.Astra("m", "low")
                opened.assert_not_called()

    def test_touched_area_covers_the_points(self):
        self.assertEqual(astra.touched_area([[-14.3, 6, 0], [15.8, 41.3, 9]]), (-15, 20, 5, 45))

    def test_wrist_roll_stays_inside_the_motor_range(self):
        self.kin.limits = np.array([[-179.7, 179.7]] * 6)
        self.kin.map.offset = np.array([0, 0, 0, 0, 95.0])
        self.assertAlmostEqual(self.kin.roll_to_motor(-161, 0), -66)
        self.assertAlmostEqual(self.kin.roll_to_motor(161, 0), -104)


if __name__ == "__main__":
    unittest.main()
