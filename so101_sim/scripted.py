"""Scripted grasp-and-place demos in the MuJoCo twin, in the style of the real teleop demos.

The sim knows exactly where the tin and the book are, so a simple controller can do the
task: open, move the jaws over the tin, descend, close, lift, carry over the book, lower,
open, back off and return. Each target is solved by inverse kinematics on the jaw-tip
midpoint, pulled towards a real demo's joint pose so the arm moves the way the demos do
(same wrist roll, same elbow-up approach) instead of the way an unconstrained IK would.

Timing, gripper opening and closing values, and the poses themselves come from the
main-camera training episodes (8-47); see ``demo_poses``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from so101_sim.env import CONTROL_HZ, VaselineEnv
from so101_sim.scene import ASSETS

DEMO_POSES_PATH = ASSETS / "demo_poses.json"
DATASET = "sumedhakethini/so101-vaseline-pi0"
MAIN_CAMERA_EPISODES = range(8, 48)


# ------------------------------------------------------------------------------ demo poses
def jaw_midpoint(data: mujoco.MjData) -> np.ndarray:
    return (data.geom("fixed_jaw_sph_tip1").xpos + data.geom("moving_jaw_sph_tip1").xpos) / 2


def extract_demo_poses(dataset: str = DATASET, path: Path = DEMO_POSES_PATH) -> dict:
    """Joint poses at each demo's grasp and release, with the jaw midpoint there. Cached as JSON."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    from so101_sim.extract import grasp_frame
    from so101_sim.joints import JointMap
    from so101_sim.scene import build_model

    root = Path(snapshot_download(dataset, repo_type="dataset", allow_patterns=["data/*"]))
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    model = build_model()
    data = mujoco.MjData(model)
    joint_map = JointMap()

    def midpoint(state):
        data.qpos[:6] = joint_map.to_sim(state)
        mujoco.mj_kinematics(model, data)
        return jaw_midpoint(data)

    grasps, releases = [], []
    for episode in MAIN_CAMERA_EPISODES:
        rows = frames[frames.episode_index == episode].sort_values("frame_index")
        state = np.stack(rows["observation.state"].to_numpy())
        action = np.stack(rows["action"].to_numpy())
        g = grasp_frame(state[:, 5])
        if g is None:
            continue
        mid = midpoint(state[g])
        if mid[2] > 0.015:  # closed in the air: a regrasp or a miss
            continue
        grasps.append({"episode": episode, "frame": g, "state": state[g].round(2).tolist(),
                       "gripper_action": round(float(action[g, 5]), 2), "jaw_mid": mid.round(4).tolist(),
                       "open": round(float(state[:g, 5].max()), 2)})
        opening = np.flatnonzero(np.diff(state[g:, 5]) > 0.8)
        if len(opening) == 0:
            continue
        r = g + int(opening[0])
        mid = midpoint(state[r])
        if 0.015 < mid[2] < 0.08 and state[r, 0] < -25:
            releases.append({"episode": episode, "frame": r, "state": state[r].round(2).tolist(),
                             "jaw_mid": mid.round(4).tolist()})
    poses = {"source": dataset, "grasps": grasps, "releases": releases}
    path.write_text(json.dumps(poses, indent=1) + "\n")
    return poses


def load_demo_poses(path: Path = DEMO_POSES_PATH) -> dict:
    if not path.is_file():
        return extract_demo_poses(path=path)
    return json.loads(path.read_text())


# ------------------------------------------------------------------------------ IK
class JawIK:
    """Joint targets (LeRobot units) that put the jaw-tip midpoint at a point, near a nominal pose."""

    def __init__(self, env: VaselineEnv):
        self.env = env
        self.model = env.model
        self.data = mujoco.MjData(env.model)  # scratch copy: never touches the episode's state
        self.low = env.joint_map.to_lerobot(env.ctrl_low)
        self.high = env.joint_map.to_lerobot(env.ctrl_high)
        lo, hi = np.minimum(self.low, self.high), np.maximum(self.low, self.high)
        self.low, self.high = lo, hi

    def midpoint(self, joints: np.ndarray) -> np.ndarray:
        self.data.qpos[:6] = self.env.joint_map.to_sim(joints)
        mujoco.mj_kinematics(self.model, self.data)
        return jaw_midpoint(self.data)

    def solve(self, target: np.ndarray, nominal: np.ndarray, seed: np.ndarray | None = None,
              pull: float = 0.0003) -> np.ndarray:
        """Solve pan, lift, elbow and wrist flex; wrist roll and gripper stay at ``nominal``.

        ``pull`` (metres per degree) weighs staying near the nominal pose against reaching the
        point exactly. Four joints for three coordinates leaves one free direction, so a weak pull
        is enough to pick the demo-like solution while keeping the reach error near a millimetre.
        """
        nominal = np.asarray(nominal, float)
        x0 = (nominal if seed is None else np.asarray(seed, float))[:4]

        def residual(x):
            joints = nominal.copy()
            joints[:4] = x
            return np.concatenate([self.midpoint(joints) - target, pull * (x - nominal[:4])])

        lo, hi = self.low[:4] + 1e-3, self.high[:4] - 1e-3
        result = least_squares(residual, np.clip(x0, lo, hi), bounds=(lo, hi), x_scale=10.0, max_nfev=200)
        joints = nominal.copy()
        joints[:4] = result.x
        return joints


# ------------------------------------------------------------------------------ plan
def min_jerk(t: np.ndarray) -> np.ndarray:
    return 10 * t**3 - 15 * t**4 + 6 * t**5


@dataclass
class Segment:
    """One move. ``target`` and ``joints`` may be callables, evaluated when the move starts."""

    name: str
    seconds: float
    gripper: float
    target: object = None  # jaw midpoint in world (Cartesian move through IK)
    joints: object = None  # joint goal in LeRobot units (joint-space move)
    style: str = "grasp"  # which demo pose the IK is pulled towards


class ScriptedPolicy:
    """Grasp-and-place from the true tin and book poses, styled after the real demos.

    Each move is planned when it starts, from the live sim state, so a tin that got nudged is
    still found. Called like the evaluation policies, so ``run_episode`` can score it too.
    """

    def __init__(self, env: VaselineEnv, poses: dict | None = None):
        self.env = env
        self.poses = poses or load_demo_poses()
        self.ik = JawIK(env)
        self._stream = None
        self.done = False
        self.plan_info: dict = {}

    @property
    def rng(self) -> np.random.Generator:
        # The env's generator, seeded by env.reset(seed): the same seed gives the same demo.
        return self.env.rng

    # -- poses picked from the demos
    def _nearest_grasp(self, jar_xy: np.ndarray) -> dict:
        grasps = self.poses["grasps"]
        dist = np.array([np.linalg.norm(np.array(g["jaw_mid"][:2]) - jar_xy) for g in grasps])
        # Pick among the three closest so the same jar spot does not always give the same style.
        order = np.argsort(dist)[:3]
        return grasps[int(self.rng.choice(order))]

    def _jar(self) -> np.ndarray:
        return self.env.data.xpos[self.env.jar_body].copy()

    def segments(self) -> list[Segment]:
        env, rng, ik = self.env, self.rng, self.ik
        jar_height = env.jar_half_height * 2
        book_pos = env.data.xpos[env.book_body].copy()
        book_rot = env.data.xmat[env.book_body].reshape(3, 3)
        book_top = float(env.book_size[2])
        start = env.state()

        grasp = self._nearest_grasp(self._jar()[:2])
        self.grasp_pose = np.array(grasp["state"], float)
        release = self.poses["releases"][int(rng.integers(len(self.poses["releases"])))]
        self.release_pose = np.array(release["state"], float)
        self.release_pose[4] = self.grasp_pose[4]  # the demos never roll the wrist while carrying

        open_to = float(np.clip(grasp["open"] + rng.normal(0, 2), 26, 40))
        close_to = float(np.clip(grasp["gripper_action"] + rng.normal(0, 2), 4, 16))
        # Place target: spread over the middle of the cover.
        sx, sy = env.book_size[0], env.book_size[1]
        local = np.array([rng.uniform(-0.25, 0.25) * sx, rng.uniform(-0.25, 0.15) * sy, 0.0])
        place_xy = (book_pos + book_rot @ local)[:2]
        aim = rng.normal(0, 0.002, 2)  # a little human imprecision in centring
        grasp_z = 0.004 + rng.uniform(0, 0.004)
        hover = jar_height + rng.uniform(0.025, 0.045)
        carry = book_top + jar_height + rng.uniform(0.03, 0.05)
        place_z = book_top + rng.uniform(0.004, 0.010)

        def above_jar(z):
            return lambda: np.append(self._jar()[:2] + aim, z)

        def pre_grasp_joints():
            # Joint-space move to above the tin: from a folded rest pose, a straight Cartesian
            # line would sweep the jaws along the table, and the IK could flip configuration.
            nominal = self.grasp_pose.copy()
            nominal[5] = open_to
            return ik.solve(above_jar(hover + 0.03)(), nominal, seed=self.grasp_pose)

        self.plan_info = {"grasp_episode": grasp["episode"], "release_episode": release["episode"],
                          "open_to": round(open_to, 1), "close_to": round(close_to, 1),
                          "place_xy": place_xy.round(3).tolist()}
        at = lambda xy, z: np.array([xy[0], xy[1], z])
        pause = lambda: float(rng.uniform(0.2, 0.6))
        return [
            Segment("wait", rng.uniform(0.5, 2.0), start[5], joints=start),
            Segment("approach", rng.uniform(2.5, 3.5), open_to, joints=pre_grasp_joints),
            Segment("hover", rng.uniform(0.6, 1.0), open_to, target=above_jar(hover)),
            Segment("descend", rng.uniform(1.2, 2.0), open_to, target=above_jar(grasp_z)),
            Segment("close", rng.uniform(0.7, 1.2), close_to, target=None),
            Segment("hold", pause(), close_to, target=None),
            Segment("lift", rng.uniform(1.0, 1.6), close_to, target=lambda: np.append(self._point[:2], carry)),
            Segment("carry", rng.uniform(1.8, 2.8), close_to, target=at(place_xy, carry), style="release"),
            Segment("lower", rng.uniform(1.0, 1.6), close_to, target=at(place_xy, place_z), style="release"),
            Segment("open", rng.uniform(0.5, 1.0), open_to, target=None, style="release"),
            Segment("back_off", rng.uniform(0.8, 1.4), open_to, target=at(place_xy, carry + 0.03), style="release"),
            Segment("return", rng.uniform(2.0, 3.0), start[5], joints=start),
            Segment("rest", rng.uniform(1.0, 2.0), start[5], joints=start),
        ]

    def _actions(self):
        """Yields one joint target per control step."""
        ik = self.ik
        current = self.env.state()
        self._point = ik.midpoint(current)
        seed = None
        for seg in self.segments():
            n = max(1, int(round(seg.seconds * CONTROL_HZ)))
            s = min_jerk(np.arange(1, n + 1) / n)
            g0 = current[5]
            if seg.joints is not None:
                goal = np.array(seg.joints() if callable(seg.joints) else seg.joints, float)
                goal[5] = seg.gripper
                for k in s:
                    yield current + k * (goal - current)
                current = goal
                self._point = ik.midpoint(current)
                seed = current
                continue
            # Cartesian move (or a gripper-only move when target is None).
            target = seg.target() if callable(seg.target) else seg.target
            target = self._point if target is None else np.asarray(target, float)
            nominal = self.release_pose if seg.style == "release" else self.grasp_pose
            for k in s:
                nom = nominal.copy()
                nom[5] = g0 + k * (seg.gripper - g0)
                q = ik.solve(self._point + k * (target - self._point), nom, seed=current if seed is None else seed)
                seed = q
                yield q
            current = q
            self._point = target
        self.done = True

    def next_action(self) -> np.ndarray:
        """The next joint target, planned against the sim as it is now."""
        try:
            self._last = next(self._stream)
        except StopIteration:
            pass
        return self._last

    # -- policy interface
    def reset(self) -> None:
        self.done = False
        self._last = self.env.state()
        self._stream = self._actions()

    def __call__(self, image_rgb, state) -> np.ndarray:
        if self._stream is None:
            self.reset()
        return np.array([self.next_action() for _ in range(20)])
