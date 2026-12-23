"""Scripted pick-and-place demos for the ramp task, styled after the 50 real ones.

The sim knows where the pot is, so a simple controller can do the task. Start poses, approach angle,
wrist roll, gripper values, release spots and timing are drawn from the real demos
(``assets/ramp/demo_poses.json``). Each move is planned when it starts, from the live state.

Recovery demos (``Randomization.recovery``) begin with a failed grasp or an off-centre approach that is
played but never recorded, because recording it would teach the policy to miss. The recording starts
in the state the failure left behind, and shows only what to do next.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import least_squares

from so101_sim import ramp_scene as scene
from so101_sim.ramp_env import CONTROL_HZ, DEMOS, RampEnv
from so101_sim.scripted import jaw_midpoint, min_jerk

FAILURES = ("beside", "too_high", "lifted_empty", "carried_empty", "off_centre")
ROLL_RANGE = (-168.0, 92.0)  # what the demos used; the wrist camera's cable limits it
MAX_RAMP_FORCE = 15.0  # N. The demos brush the ramp; a hard push is a bad example.


class RampIK:
    """Five joints (LeRobot units) that put the jaw midpoint at a point, with a chosen jaw direction."""

    def __init__(self, env: RampEnv):
        self.env, self.model = env, env.model
        self.data = mujoco.MjData(env.model)  # scratch copy: never touches the episode

    def limits(self):
        a, b = self.env.joint_map.to_lerobot(self.env.ctrl_low), self.env.joint_map.to_lerobot(self.env.ctrl_high)
        lo, hi = np.minimum(a, b)[:5] + 0.5, np.maximum(a, b)[:5] - 0.5
        lo[4], hi[4] = max(lo[4], ROLL_RANGE[0]), min(hi[4], ROLL_RANGE[1])
        return lo, hi

    def forward(self, joints):
        """Jaw midpoint, pointing direction of the gripper, and unit vector across the jaws."""
        d = self.data
        d.qpos[:6] = self.env.joint_map.to_sim(joints)
        mujoco.mj_kinematics(self.model, d)
        across = d.geom("moving_jaw_sph_tip1").xpos - d.geom("fixed_jaw_sph_tip1").xpos
        return jaw_midpoint(d).copy(), -d.body("gripper").xmat.reshape(3, 3)[:, 2], across / (np.linalg.norm(across) + 1e-9)

    def solve(self, target, nominal, seed, across=None, point=None, pull=0.0002):
        """``across``/``point``: wanted jaw direction and pointing direction, both optional."""
        nominal, seed = np.asarray(nominal, float), np.asarray(seed, float)
        lo, hi = self.limits()

        def residual(x):
            joints = np.append(x, nominal[5])
            mid, down, jaw = self.forward(joints)
            out = [mid - target, pull * (x - nominal[:5]) * [1, 1, 1, 1, 0.3 if across is not None else 3]]
            if across is not None:
                out.append(0.03 * np.cross(jaw, across))
            if point is not None:
                out.append(0.015 * (down - point))
            return np.concatenate(out)

        result = least_squares(residual, np.clip(seed[:5], lo, hi), bounds=(lo, hi), x_scale=10.0, max_nfev=60)
        return np.append(result.x, nominal[5])


class RampPolicy:
    def __init__(self, env: RampEnv):
        self.env, self.ik = env, RampIK(env)
        self.done, self.info, self.recording = False, {}, True

    def reset(self) -> None:
        self.done, self._last = False, self.env.state()
        share = self.env.rand.recovery
        self.failure = FAILURES[self.env.rng.integers(len(FAILURES))] if share and self.env.rng.random() < share else None
        self.recording = self.failure is None
        self.info = {"failure": self.failure}
        self._stream = self._actions()

    def next_action(self) -> np.ndarray:
        """The next command. Moves are planned in joint positions; the arm settles off its command."""
        try:
            self._last = next(self._stream)
        except StopIteration:
            pass
        return self._last - self.env.settle

    # ------------------------------------------------------------------ moves
    def _hold(self, seconds, current):
        for _ in range(int(round(seconds * CONTROL_HZ))):
            yield current

    def _joint_move(self, current, goal, seconds):
        n = max(1, int(round(seconds * CONTROL_HZ)))
        for k in min_jerk(np.arange(1, n + 1) / n):
            yield current + k * (goal - current)

    def _line(self, current, target, gripper, seconds, **aim):
        """Straight move of the jaw midpoint while the gripper goes to ``gripper``."""
        n = max(1, int(round(seconds * CONTROL_HZ)))
        origin, g0, seed = self.ik.forward(current)[0], current[5], current
        for k in min_jerk(np.arange(1, n + 1) / n):
            nominal = np.append(current[:5], g0 + k * (gripper - g0))
            seed = self.ik.solve(origin + k * (target - origin), nominal, seed, **aim)
            yield seed

    def _fail(self, current, above, aim, normal, closing):
        """A grasp that goes wrong in the way ``self.failure`` names. Not recorded."""
        env, ik, rng, kind = self.env, self.ik, self.env.rng, self.failure
        jar = env.data.xpos[env.jar_body].copy()
        turn, miss = rng.uniform(0, 2 * np.pi), rng.uniform(0.015, 0.045)
        if kind == "too_high":
            miss = rng.uniform(0, 0.02)
        spot = jar + miss * np.array([np.cos(turn), np.sin(turn), 0])
        height = {"too_high": rng.uniform(0.022, 0.04), "off_centre": rng.uniform(0.01, 0.06)}.get(kind, rng.uniform(0, 0.012))
        yield from self._joint_move(current, above, 1.5); current = self._last
        yield from self._line(current, spot + normal * 0.06, above[5], 0.5, **aim); current = self._last
        yield from self._line(current, spot + normal * height, above[5], 0.8, **aim); current = self._last
        if kind == "off_centre":
            return
        yield from self._line(current, ik.forward(current)[0], closing, 0.5, **aim); current = self._last
        if kind in ("lifted_empty", "carried_empty"):
            yield from self._line(current, ik.forward(current)[0] + [0, 0, rng.uniform(0.04, 0.10)], closing, 0.7); current = self._last
        if kind == "carried_empty":
            place = [d for d in DEMOS if d["rel_loc"]]
            goal = np.array(place[rng.integers(len(place))]["release"])
            goal[4] = current[4]
            goal[5] = closing if rng.random() < 0.5 else 40.0  # some have already let go of nothing
            goal[:4] = current[:4] + rng.uniform(0.4, 1.0) * (goal[:4] - current[:4])
            yield from self._joint_move(current, goal, 1.3)

    def _actions(self):
        env, ik, rng = self.env, self.ik, self.env.rng
        if self.failure:
            yield from self._demo(self._last, fail=True)
            yield from self._hold(0.2, self._last)
            env.start_scoring()
            self.recording = True
        yield from self._demo(env.state() if not self.failure else self._last)

    def _demo(self, current, fail=False):
        env, ik, rng = self.env, self.ik, self.env.rng
        jar = env.data.xpos[env.jar_body].copy()
        rot = env.data.xmat[env.jar_body].reshape(3, 3)
        normal = rot[:, 2] * np.sign(rot[2, 2])

        near = sorted(DEMOS, key=lambda d: np.hypot(*(np.array(d["grasp_mid"][:2]) - jar[:2])))[:5]
        demo = near[rng.integers(len(near))]
        other = DEMOS[rng.integers(len(DEMOS))]
        opening = float(np.clip(demo["open"] + rng.normal(0, 4), 40, 60))
        closing = float(np.clip(other["grasp_cmd"] + rng.normal(0, 1.5), 0, 11))
        style = np.array(demo["grasp"])
        style[5] = opening

        # Close across the pot's width or its length, whichever keeps the wrist nearest the demo's roll.
        best = None
        for axis in (rot[:, 1], rot[:, 0]):
            for roll in (style[4], style[4] + 90, style[4] - 90, style[4] + 180, style[4] - 180):
                seed = np.append(style[:4], [np.clip(roll, *[v[4] for v in ik.limits()]), opening])
                aim = dict(across=axis, point=-normal)
                q = ik.solve(jar + normal * 0.06, seed, seed, **aim)
                mid, down, jaw = ik.forward(q)
                cost = abs(q[4] - current[4]) + 4000 * np.linalg.norm(mid - jar - normal * 0.06) + 400 * np.linalg.norm(np.cross(jaw, axis))
                cost += 60 * (axis is not None and abs(axis @ rot[:, 0]) > 0.5)
                if best is None or cost < best[0]:
                    best = (cost, q, aim)
        _, above, aim = best
        if fail:
            yield from self._fail(current, above, aim, normal, closing)
            return
        if self.failure:  # off the pot first: straight up, opening
            yield from self._hold(rng.uniform(0.0, 0.2), current)
            if ik.forward(current)[0][2] - jar[2] < 0.06:
                yield from self._line(current, ik.forward(current)[0] + [0, 0, rng.uniform(0.05, 0.08)], opening, rng.uniform(0.5, 0.9)); current = self._last

        # Reach: a via point near the pot but off it, as a person does, then over it, then down.
        miss = np.append(rng.normal(0, 0.018, 2), abs(rng.normal(0.02, 0.015)))
        via = ik.solve(jar + normal * 0.07 + miss, above, above, **aim)
        yield from self._hold(rng.uniform(0.0, 0.35), current)
        yield from self._joint_move(current, via, rng.uniform(1.0, 2.0) if self.failure else rng.uniform(1.8, 3.4)); current = self._last
        yield from self._hold(rng.uniform(0, 0.3), current)
        depth = rng.uniform(-0.006, -0.001) if scene.locate(jar) else rng.uniform(-0.012, -0.006)  # gentler on the slope
        slip = np.append(rng.normal(0, 0.002, 2), 0)
        for height, seconds in ((0.045, rng.uniform(0.7, 1.3)), (depth, rng.uniform(0.8, 1.5))):
            jar = env.data.xpos[env.jar_body].copy()
            yield from self._line(current, jar + normal * height + slip, opening, seconds, **aim); current = self._last
        yield from self._hold(rng.uniform(0.05, 0.3), current)
        yield from self._line(current, ik.forward(current)[0], closing, rng.uniform(0.5, 1.0), **aim); current = self._last
        yield from self._hold(rng.uniform(0.15, 0.45), current)
        point = ik.forward(current)[0]
        yield from self._line(current, point + [0, 0, rng.uniform(0.06, 0.09)], closing, rng.uniform(0.6, 1.0)); current = self._last

        # Over the ramp, uphill of the tape, at a height and angle one of the demos used.
        places = [d for d in DEMOS if d["rel_loc"]]
        place = places[rng.integers(len(places))]
        which = place["rel_loc"][0]
        origin, frame = scene.wedge_frame(which)
        local = np.array([rng.uniform(scene.tape_local_x(which)[0] + 0.042, 0.105), rng.uniform(-0.055, 0.055)])
        height = scene.surface_height(local[0]) + rng.uniform(0.038, 0.075)
        target = origin + frame @ np.array([*local, height])
        nominal = np.array(place["release"])
        nominal[4] = current[4] + rng.uniform(-25, 25)
        nominal[5] = closing
        release = ik.solve(target, nominal, nominal)
        over = ik.solve(target + [-0.05, 0, rng.uniform(0.05, 0.08)], release, release)
        yield from self._joint_move(current, over, rng.uniform(1.2, 2.0)); current = self._last
        yield from self._joint_move(current, release, rng.uniform(0.6, 1.2)); current = self._last
        yield from self._hold(rng.uniform(0.1, 0.4), current)
        opened = current.copy()
        opened[5] = float(np.clip(other["final_open"] + rng.normal(0, 3), 32, 50))
        yield from self._joint_move(current, opened, rng.uniform(0.35, 0.7)); current = self._last
        yield from self._hold(rng.uniform(0.35, 0.7), current)
        self.info.update(demo=demo["episode"], opening=round(opening, 1), closing=round(closing, 1), wedge=which, local=local.round(3).tolist())
        self.done = True


def rollout(env: RampEnv, policy: RampPolicy, seed: int, record=None, max_steps: int = 900) -> str:
    """One scripted episode. With ``record(obs, action)``, renders and hands over each frame."""
    env.reset(seed)
    policy.reset()
    while not policy.done and env.steps < max_steps:
        recorded, before = policy.recording, env.state()
        action = policy.next_action()
        if policy.done:
            break
        if policy.recording and not recorded and env.gripped:
            return "failure_grasped_it"
        if record is not None and policy.recording:
            obs = env.observation()  # planning an action does not move the arm
            assert np.allclose(obs["state"], before)
            record(obs, action)
        env.step(action)
    if env.outcome() == "success" and env.ramp_force > MAX_RAMP_FORCE:
        return "arm_hit_ramp"
    return env.outcome()
