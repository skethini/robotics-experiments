"""New ramp demos made from the 50 human ones: same hand motion, new pot spot.

A teleoperated demo is a path of the jaws relative to the pot. This picks a demo whose pot was near the
new spot, turns and shifts its path so it reaches the new spot, and lets the change fade out on the way
to the ramp, so the release is where the person released it. The simulator then plays it, and only tries
that really place the pot are kept. (The idea is MimicGen's.)

    python -m so101_sim.ramp_human     # rebuild assets/ramp/demo_tracks.npz from the teleop dataset

Demos with the pot already on the ramp are left out: their path depends on the slope.
"""

from __future__ import annotations

import mujoco
import numpy as np

from so101_sim import ramp_scene as scene
from so101_sim.ramp_env import ACTION_DELAY, CONTROL_HZ, DEMOS
from so101_sim.ramp_scripted import RampPolicy

TRACKS = scene.RAMP_ASSETS / "demo_tracks.npz"


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def turned(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class HumanPolicy(RampPolicy):
    """Plays varied human demos for a ``share`` of episodes and the scripted ones for the rest."""

    def __init__(self, env, share: float = 1.0):
        super().__init__(env)
        self.share = share
        stored = np.load(TRACKS)
        self.tracks = {int(k): stored[k].astype(float) for k in stored.files}
        self.usable = [d for d in DEMOS if not d["g_on"] and d["episode"] in self.tracks]

    def reset(self) -> None:
        env = self.env
        if scene.locate(env.data.xpos[env.jar_body]) or env.rng.random() >= self.share:
            return super().reset()
        self.done, self.failure, self.recording = False, None, True
        jar = env.data.xpos[env.jar_body].copy()
        near = sorted(self.usable, key=lambda d: np.hypot(*(np.array(d["grasp_mid"][:2]) - jar[:2])))[:8]
        demo = near[env.rng.integers(len(near))]
        self._last = env.state()
        self._path = self._bend(demo, jar)
        self.info = {"failure": None, "human_demo": demo["episode"]}
        self._stream = self._play()

    def _bend(self, demo, jar) -> np.ndarray:
        """The demo's joint path, led to the new pot spot. Also turns the pot to face the jaws."""
        env, ik, rng = self.env, self.ik, self.env.rng
        track, grasp, release = self.tracks[demo["episode"]], demo["g"], demo["rel"]
        old = np.array(demo["grasp_mid"])
        new = np.array([jar[0], jar[1], np.clip(old[2], scene.MAT_Z + 0.001, scene.MAT_Z + 0.009)])
        turn = np.arctan2(new[1], new[0]) - np.arctan2(old[1], old[0])
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        looking = np.abs(self._last[:4] - track[0, :4]).max() > 25  # not starting where this demo did
        first = int(0.35 * grasp) if looking else 0
        speed = rng.uniform(0.85, 1.25)
        frames = np.arange(first, len(track) - 1, speed)
        path, seed = [], None
        for t in frames:
            i = int(t)
            pose = track[i] + (t - i) * (track[i + 1] - track[i])
            there = 1.0 if looking else smooth((t - first) / (0.5 * (grasp - first)))
            if t > grasp:
                there = 1 - smooth((t - grasp - 15) / (0.7 * max(1, release - grasp)))
            mid, down, across = ik.forward(pose)
            spin = turned(there * turn)
            nominal = pose.copy()
            nominal[0] -= np.rad2deg(there * turn)
            seed = nominal if seed is None else seed
            seed = ik.solve(spin @ (mid - old) + old + there * (new - old), nominal, seed, across=spin @ across, point=spin @ down)
            path.append(seed)
        path = np.array(path)
        # The person turned the wrist to fit the pot, so the pot must lie the matching way.
        across = ik.forward(path[np.searchsorted(frames, grasp)])[2]
        yaw = np.arctan2(across[1], across[0]) - np.pi / 2 + rng.normal(0, 0.12) + np.pi * rng.integers(2)
        flat, flip, quat = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(flat, [0.0, 0, 1], yaw)
        mujoco.mju_axisAngle2Quat(flip, [1.0, 0, 0], np.pi * rng.integers(2))
        mujoco.mju_mulQuat(quat, flat, flip)
        env.data.qpos[env.jar_qpos + 3:env.jar_qpos + 7] = quat
        mujoco.mj_forward(env.model, env.data)
        return path

    def _play(self):
        rng, path = self.env.rng, self._path
        yield from self._hold(rng.uniform(0.0, 0.3), self._last)
        gap = np.abs(path[0] - self._last)[:4].max()
        yield from self._joint_move(self._last, path[0], max(0.3, gap / rng.uniform(35, 60)))
        yield from path
        yield from self._hold(0.5, path[-1])
        self.done = True


def build() -> None:
    import glob
    from pathlib import Path

    import pandas as pd

    root = Path.home() / ".cache/huggingface/lerobot/local/so101-vaseline-tape"
    data = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(root / "data/*/*.parquet"))))
    tracks = {}
    for episode, rows in data.groupby("episode_index"):
        rows = rows.sort_values("frame_index")
        joints, action = np.stack(rows["observation.state"]), np.stack(rows["action"])
        # The arm follows its command this many frames later; line the gripper's command up with the arm.
        lag = ACTION_DELAY + 1
        joints[:, 5] = np.r_[np.repeat(action[:1, 5], lag), action[:-lag, 5]]
        tracks[str(episode)] = joints.astype(np.float32)
    np.savez_compressed(TRACKS, **tracks)
    print(f"{TRACKS}: {len(tracks)} demos at {CONTROL_HZ} Hz, {TRACKS.stat().st_size // 1024} KB")


if __name__ == "__main__":
    build()
