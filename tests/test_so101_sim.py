import tempfile
import unittest
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101_sim.env import CONTROL_HZ, Randomization, TaskDistribution, VaselineEnv
from so101_sim.evaluate import ReplayPolicy, run_episode, wilson_interval
from so101_sim.joints import ARM_JOINTS, JointMap
from so101_sim.scene import HEIGHT, WIDTH, CameraParams, build_model, project, robot_geom_ids, unproject_to_plane

REST = [-10.0, -98.0, 99.0, 72.0, -160.0, 1.0]


def make_joint_map(signs=(1, 1, 1, 1, 1)) -> JointMap:
    return JointMap(dict(zip(ARM_JOINTS, [1.0, -2.0, 3.0, -4.0, 5.0])), dict(zip(ARM_JOINTS, signs)))


class JointMapTest(unittest.TestCase):
    def test_round_trip(self):
        joint_map = make_joint_map(signs=(1, -1, 1, 1, -1))
        values = np.array([12.0, -40.0, 33.0, 80.0, -150.0, 37.0])
        np.testing.assert_allclose(joint_map.to_lerobot(joint_map.to_sim(values)), values)

    def test_gripper_scale_matches_urdf_limits(self):
        joint_map = make_joint_map()
        self.assertAlmostEqual(joint_map.to_sim([0, 0, 0, 0, 0, 0])[5], -0.174533)
        self.assertAlmostEqual(joint_map.to_sim([0, 0, 0, 0, 0, 100])[5], 1.74533)


class SceneTest(unittest.TestCase):
    def test_scene_has_camera_arm_and_free_jar(self):
        model = build_model()
        self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front"), 0)
        self.assertGreater(len(robot_geom_ids(model)), 10)
        self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "camera_mount"), -1)
        roll = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_roll")
        self.assertLess(model.jnt_range[roll][0], np.deg2rad(-185))
        jar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jar")
        self.assertEqual(model.jnt_type[jar], mujoco.mjtJoint.mjJNT_FREE)

    def test_project_and_unproject_round_trip(self):
        quat = np.array([0.73, 0.31, 0.19, 0.58])
        camera = CameraParams(pos=[0.66, -0.18, 0.49], quat=(quat / np.linalg.norm(quat)).tolist(), fovy=36.0)
        points = np.array([[0.2, 0.0, 0.02], [0.3, 0.1, 0.02], [0.1, -0.1, 0.02]])
        back = unproject_to_plane(camera, project(camera, points), 0.02)
        np.testing.assert_allclose(back, points, atol=1e-9)


class EnvTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        plate = Path(self.tmp.name) / "plate.png"
        cv2.imwrite(str(plate), np.full((HEIGHT, WIDTH, 3), 128, np.uint8))
        task = TaskDistribution(jar_xy=[[0.28, 0.05]], book_pose=[0.22, -0.12, 0.3],
                                book_size=[0.229, 0.152, 0.022], start_states=[REST])
        self.env = VaselineEnv(plate_path=plate, task=task, joint_map=make_joint_map())

    def tearDown(self):
        self.tmp.cleanup()

    def place_jar(self, xy, z):
        env = self.env
        adr = env.jar_qpos
        env.data.qpos[adr:adr + 3] = [xy[0], xy[1], z]
        env.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        env.data.qvel[env.jar_dof:env.jar_dof + 6] = 0
        mujoco.mj_forward(env.model, env.data)

    def test_reset_is_deterministic_per_seed(self):
        env = self.env
        env.reset(7)
        jar, state = env.data.xpos[env.jar_body].copy(), env.state().copy()
        env.reset(8)
        env.reset(7)
        np.testing.assert_allclose(env.data.xpos[env.jar_body], jar)
        np.testing.assert_allclose(env.state(), state)

    def test_observation_is_full_size_rgb(self):
        obs = self.env.reset(1)
        self.assertEqual(obs["image"].shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(obs["image"].dtype, np.uint8)
        self.assertEqual(obs["state"].shape, (6,))

    def test_holding_the_start_pose_keeps_the_arm_still(self):
        env = self.env
        env.reset(3)
        start = env.state()
        for _ in range(CONTROL_HZ):
            env.step(start)
        self.assertLess(np.abs(env.state()[:5] - start[:5]).max(), 2.0)
        self.assertEqual(env.outcome(), "never_touched")

    def test_goal_is_capped_like_the_real_client(self):
        env = self.env
        env.reset(0)
        present = env.state()
        env.step(present + np.array([90.0, 0, 0, 0, 0, 0]))
        target = env.joint_map.to_lerobot(env.data.ctrl[:6])
        self.assertAlmostEqual(target[0], present[0] + 15.0, places=6)

    def test_jar_resting_on_book_counts_as_success_after_one_second(self):
        env = self.env
        env.reset(0)
        book = env.data.xpos[env.book_body]
        self.place_jar(book[:2], env.book_size[2] + env.jar_half_height + 0.002)
        hold = env.state()
        for _ in range(CONTROL_HZ + 10):
            env.step(hold)
        self.assertTrue(env.jar_on_book_footprint())
        self.assertTrue(env.success())
        self.assertEqual(env.outcome(), "success")

    def test_jar_on_the_mat_is_not_success(self):
        env = self.env
        env.reset(0)
        hold = env.state()
        for _ in range(CONTROL_HZ + 10):
            env.step(hold)
        self.assertFalse(env.success())

    def test_run_episode_times_out_and_reports_outcome(self):
        hold = self.env.reset(0)["state"]
        policy = ReplayPolicy(np.repeat(hold[None], 40, axis=0), chunk=20)
        result = run_episode(self.env, policy, seed=0, max_seconds=1.0, video_path=None)
        self.assertEqual(result["steps"], CONTROL_HZ)
        self.assertEqual(result["outcome"], "never_touched")
        self.assertEqual(result["policy_queries"], 2)


class EvaluateTest(unittest.TestCase):
    def test_replay_policy_returns_chunks_then_holds(self):
        actions = np.arange(50 * 6, dtype=float).reshape(50, 6)
        policy = ReplayPolicy(actions, chunk=20)
        self.assertEqual(len(policy(None, None)), 20)
        self.assertEqual(len(policy(None, None)), 20)
        self.assertEqual(len(policy(None, None)), 10)
        np.testing.assert_allclose(policy(None, None), np.repeat(actions[-1:], 20, axis=0))

    def test_wilson_interval(self):
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_no_randomization_fields(self):
        self.assertEqual(Randomization(0, False, 0, 0, 0, 0, 0, 0, 0).image_shift_px, 0)


class ScriptedTest(unittest.TestCase):
    """The scripted demo controller on the real scene assets (no rendering)."""

    @classmethod
    def setUpClass(cls):
        from so101_sim.scripted import ScriptedPolicy

        cls.env = VaselineEnv(render=False)
        cls.policy = ScriptedPolicy(cls.env)

    def run_seed(self, seed):
        self.env.reset(seed)
        self.policy.reset()
        actions = []
        while not self.policy.done and self.env.steps < 1200:
            actions.append(self.policy.next_action())
            self.env.step(actions[-1])
        return np.array(actions)

    def test_ik_reaches_point(self):
        target = np.array([0.27, 0.04, 0.02])
        nominal = np.array(self.policy.poses["grasps"][0]["state"], float)
        joints = self.policy.ik.solve(target, nominal)
        self.assertLess(np.linalg.norm(self.policy.ik.midpoint(joints) - target), 0.002)
        self.assertAlmostEqual(joints[4], nominal[4])  # wrist roll kept

    def test_scripted_episode_places_tin(self):
        self.run_seed(0)
        self.assertEqual(self.env.outcome(), "success")

    def test_same_seed_same_demo(self):
        np.testing.assert_allclose(self.run_seed(3), self.run_seed(3))


if __name__ == "__main__":
    unittest.main()
