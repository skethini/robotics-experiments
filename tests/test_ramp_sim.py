"""Ramp-task simulator: geometry, the success rule, the scripted demos and the recorded features."""

import unittest

import mujoco
import numpy as np

from so101_sim import ramp_scene as scene
from so101_sim.ramp_env import LOOK, RampEnv, Randomization
from so101_sim.ramp_human import HumanPolicy
from so101_sim.ramp_scripted import RampPolicy, rollout


class RampSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = RampEnv(render=False)

    def drop(self, which, local_x, held=True):
        """Let the pot fall from just over the ramp at ``local_x`` (uphill positive)."""
        env = self.env
        env.reset(0)
        origin, rot = scene.wedge_frame(which)
        pos = origin + rot @ np.array([local_x, 0, scene.surface_height(local_x) + 0.03])
        a = env.jar_qpos
        env.data.qpos[a:a + 7] = [*pos, 1, 0, 0, 0]
        env.data.qvel[:] = 0
        mujoco.mj_forward(env.model, env.data)
        env.held = held
        hold = env.state() - env.settle
        for _ in range(15):
            env.step(hold)
        return env

    def test_pot_dropped_above_the_tape_succeeds(self):
        for which in ("front", "back"):
            self.assertTrue(self.drop(which, 0.085).success, which)

    def test_pot_on_or_below_the_tape_fails(self):
        for which in ("front", "back"):
            for x in (sum(scene.tape_local_x(which)) / 2, -0.06):
                env = self.drop(which, x)
                self.assertFalse(env.success)
                self.assertEqual(env.outcome(), "below_tape")

    def test_hovering_does_not_count(self):
        env = self.drop("front", 0.085, held=False)
        self.assertFalse(env.success)

    def test_reading_shows_only_part_of_the_squeeze(self):
        env = self.env
        env.reset(0)
        env.data.qpos[5] = env.joint_map.to_sim([0, 0, 0, 0, 0, 20])[5]
        env.command[5] = 0.0
        env.squeeze = 0.0
        self.assertAlmostEqual(env.state()[5], 20, places=1)
        env.squeeze = 1.0
        self.assertAlmostEqual(env.state()[5], 20 * 0.36, places=1)

    def test_scripted_demos_mostly_succeed_and_repeat(self):
        policy = RampPolicy(self.env)
        outcomes = [rollout(self.env, policy, seed) for seed in range(12)]
        self.assertGreaterEqual(outcomes.count("success"), 6, outcomes)
        self.assertEqual(outcomes[:3], [rollout(self.env, policy, seed) for seed in range(3)])

    def test_wide_episodes_succeed_repeat_and_stay_stable(self):
        env = RampEnv(render=False, randomization=Randomization.wide())
        policy = HumanPolicy(env, 0.5)
        outcomes, kinds = [], set()
        for seed in range(40):
            outcomes.append(rollout(env, policy, seed))
            if outcomes[-1] == "success":
                kinds.add("human" if "human_demo" in policy.info else policy.failure or "scripted")
        self.assertGreaterEqual(outcomes.count("success"), 20, outcomes)
        self.assertEqual(outcomes.count("unstable"), 0)
        self.assertLessEqual({"human", "scripted"}, kinds)
        self.assertGreaterEqual(len(kinds), 5, kinds)
        self.assertEqual(outcomes[:6], [rollout(env, policy, seed) for seed in range(6)])

    def test_the_failed_grasp_itself_is_not_recorded(self):
        """A recovery demo starts with the pot down and not held, away from the usual start pose."""
        env = RampEnv(render=False, randomization=Randomization.wide())
        env.render_front = env.render_wrist = lambda: None
        policy, checked = RampPolicy(env), 0
        for seed in range(60):
            first = []

            def record(obs, action):
                if not first:
                    first.append((env.steps, env.held, env.gripped, obs["state"].copy()))

            if rollout(env, policy, seed, record=record) != "success" or not policy.failure:
                continue
            steps, held, gripped, state = first[0]
            self.assertEqual((steps, held, gripped), (0, False, False), policy.failure)
            self.assertGreater(np.abs(state[:4] - LOOK[:4]).max(), 10)
            checked += 1
            if checked == 6:
                break
        self.assertEqual(checked, 6)

    def test_look_pose_is_clear_and_sees_the_mat(self):
        env = self.env
        env.reset(0, start_state=LOOK)
        self.assertFalse(env._arm_touches_scene())
        self.assertGreater(env.data.site("gripperframe").xpos[2], 0.12)

    def test_images_match_the_recorded_features(self):
        from so101_sim.ramp_generate import FEATURES

        obs = RampEnv().observation()
        for camera in ("front", "wrist"):
            self.assertEqual(obs[camera].shape, FEATURES[f"observation.images.{camera}"]["shape"])
            self.assertEqual(obs[camera].dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
