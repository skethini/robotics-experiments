"""Vaseline-on-book task in the MuJoCo twin.

Observations and actions are in LeRobot units, exactly what ``pi0_base_server``
receives and returns for the real arm: one 1280x720 RGB front image, six joint
values (five calibrated motor degrees, gripper 0-100), six joint targets.

The front image is the sim arm, book and jar drawn over the real empty-table
plate, with the sim's shadows darkening the plate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101_sim.joints import JointMap
from so101_sim.scene import ASSETS, HEIGHT, WIDTH, SceneConfig, build_spec, object_geom_ids, robot_geom_ids

PLATE_PATH = ASSETS / "plate.png"
TASK_PATH = ASSETS / "task_distribution.json"
CONTROL_HZ = 30
PHYSICS_DT = 1.0 / 450.0
# pi0_base_client.py caps each goal at 15 of the follower's units from the present position.
MAX_RELATIVE_TARGET = 15.0

GRIPPER_GEOM_PREFIXES = ("fixed_jaw", "moving_jaw")

# Plain int: comparing a NumPy array to the enum object runs elementwise in Python (~0.3 s/frame).
GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)


@dataclass
class TaskDistribution:
    """Initial conditions seen in training, estimated from the episode start frames."""

    jar_xy: list[list[float]] = field(default_factory=lambda: [[0.27, 0.06]])
    book_pose: list[float] = field(default_factory=lambda: [0.20, -0.10, 0.0])  # x, y, yaw
    book_size: list[float] = field(default_factory=lambda: [0.229, 0.152, 0.022])
    start_states: list[list[float]] = field(default_factory=lambda: [[0.0, -100.0, 100.0, 70.0, -150.0, 1.0]])
    episodes: list[int] = field(default_factory=list)  # dataset episode of each jar_xy / start_states entry
    grasp_xy: list[list[float] | None] = field(default_factory=list)  # where the demo's jaws closed, per episode

    @classmethod
    def load(cls, path: Path = TASK_PATH) -> "TaskDistribution":
        if not path.is_file():
            return cls()
        data = json.loads(path.read_text())
        keys = ("jar_xy", "book_pose", "book_size", "start_states", "episodes", "grasp_xy")
        return cls(**{k: data[k] for k in keys if k in data})

    def for_episode(self, episode: int, jar_from: str = "image") -> tuple[list[float], list[float]]:
        """Jar position and arm start state for one training episode.

        ``jar_from="image"`` is the jar seen in the first frame, through the camera calibration.
        ``jar_from="grasp"`` is where the demo's jaws closed, from forward kinematics.
        """
        if episode not in self.episodes:
            raise KeyError(f"Episode {episode} has no estimated jar position")
        i = self.episodes.index(episode)
        if jar_from == "grasp":
            if i >= len(self.grasp_xy) or self.grasp_xy[i] is None:
                raise KeyError(f"Episode {episode} has no grasp at the table")
            return self.grasp_xy[i], self.start_states[i]
        return self.jar_xy[i], self.start_states[i]


@dataclass
class Randomization:
    jar_xy_noise_m: float = 0.01
    jar_yaw: bool = True
    book_xy_noise_m: float = 0.005
    book_yaw_noise_rad: float = np.deg2rad(2.0)
    start_state_noise: float = 1.0  # LeRobot units
    image_shift_px: float = 12.0  # the real camera moved about this much between episodes
    image_scale: float = 0.01
    brightness: float = 0.08
    light_jitter_m: float = 0.15


class VaselineEnv:
    def __init__(
        self,
        plate_path: Path = PLATE_PATH,
        task: TaskDistribution | None = None,
        randomization: Randomization | None = None,
        joint_map: JointMap | None = None,
        max_relative_target: float | None = MAX_RELATIVE_TARGET,
        render: bool = True,
    ):
        self.task = task or TaskDistribution.load()
        self.rand = randomization or Randomization()
        self.joint_map = joint_map or JointMap()
        self.max_relative_target = max_relative_target
        bx, by, byaw = self.task.book_pose
        config = SceneConfig(book_size=tuple(self.task.book_size), book_pos=(bx, by), book_yaw=byaw)
        spec = build_spec(config)
        self.model = spec.compile()
        self.model.opt.timestep = PHYSICS_DT
        self.data = mujoco.MjData(self.model)
        self.substeps = int(round(1.0 / (CONTROL_HZ * PHYSICS_DT)))

        m = self.model
        self.jar_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "jar")
        self.book_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "book")
        self.jar_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("jar_base", "jar_lid")}
        self.book_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("book_pages", "book_cover")}
        self.mat_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mat")
        self.gripper_geoms = {
            g for g in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(GRIPPER_GEOM_PREFIXES)
            or m.geom_bodyid[g] in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper"),
                                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"))
        }
        self.jar_qpos = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "jar")]
        self.jar_dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "jar")]
        self.jar_half_height = float(m.geom_size[min(self.jar_geoms)][1] * 2)
        self.book_size = np.array(self.task.book_size)
        self.book_pos0 = m.body_pos[self.book_body].copy()
        self.book_quat0 = m.body_quat[self.book_body].copy()
        self.light_pos0 = m.light_pos.copy()
        self.ctrl_low = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = m.actuator_ctrlrange[:, 1].copy()

        self.render_enabled = render
        if render:
            plate = cv2.imread(str(plate_path))
            if plate is None:
                raise FileNotFoundError(f"No background plate at {plate_path}. Run so101_sim.plate first.")
            self.plate = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            self.renderer = mujoco.Renderer(m, HEIGHT, WIDTH)
            # Lookup table indexed by segmentation geom id; the extra last slot catches id -1 (background).
            self.drawn_lut = np.zeros(m.ngeom + 1, bool)
            self.drawn_lut[np.concatenate([robot_geom_ids(m), object_geom_ids(m)])] = True
        self.rng = np.random.default_rng(0)
        self._image_jitter = (0.0, 0.0, 1.0, 1.0)
        self.reset(0)

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int, jar_xy: np.ndarray | None = None, start_state: np.ndarray | None = None) -> dict:
        """New episode. ``jar_xy`` and ``start_state`` override the sampled ones (used to replay a demo)."""
        self.rng = np.random.default_rng(seed)
        rng, r, m, d = self.rng, self.rand, self.model, self.data
        mujoco.mj_resetData(m, d)

        yaw = rng.normal(0.0, r.book_yaw_noise_rad)
        m.body_pos[self.book_body] = self.book_pos0 + np.append(rng.normal(0.0, r.book_xy_noise_m, 2), 0.0)
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array([0.0, 0.0, 1.0]), yaw)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, self.book_quat0)
        m.body_quat[self.book_body] = out

        if start_state is None:
            start = np.array(self.task.start_states[rng.integers(len(self.task.start_states))], dtype=float)
            start = start + rng.normal(0.0, r.start_state_noise, 6)
        else:
            start = np.array(start_state, dtype=float)
        start[5] = max(0.0, start[5])
        qarm = np.clip(self.joint_map.to_sim(start), self.ctrl_low, self.ctrl_high)
        d.qpos[:6] = qarm
        d.ctrl[:6] = qarm

        if jar_xy is None:
            jar_xy = np.array(self.task.jar_xy[rng.integers(len(self.task.jar_xy))], dtype=float)
            jar_xy = jar_xy + rng.normal(0.0, r.jar_xy_noise_m, 2)
        jar_xy = np.asarray(jar_xy, dtype=float)
        jar_yaw = rng.uniform(0, 2 * np.pi) if r.jar_yaw else 0.0
        a = self.jar_qpos
        d.qpos[a:a + 3] = [jar_xy[0], jar_xy[1], self.jar_half_height + 0.0005]
        d.qpos[a + 3:a + 7] = [np.cos(jar_yaw / 2), 0, 0, np.sin(jar_yaw / 2)]

        m.light_pos[:] = self.light_pos0 + rng.uniform(-r.light_jitter_m, r.light_jitter_m, self.light_pos0.shape)
        self._image_jitter = (
            rng.uniform(-r.image_shift_px, r.image_shift_px),
            rng.uniform(-r.image_shift_px, r.image_shift_px),
            1.0 + rng.uniform(-r.image_scale, r.image_scale),
            1.0 + rng.uniform(-r.brightness, r.brightness),
        )
        mujoco.mj_forward(m, d)
        # Let the jar settle on the mat.
        for _ in range(int(0.2 / PHYSICS_DT)):
            mujoco.mj_step(m, d)
        self.jar_start = d.xpos[self.jar_body].copy()
        self.jar_max_lift = 0.0
        self.touched = False
        self.steps = 0
        self._on_book_steps = 0
        return self.observation()

    def step(self, action: np.ndarray) -> dict:
        """Hold one joint target for one control step. Returns the state only; call observation() for an image."""
        action = np.asarray(action, dtype=float)
        if self.max_relative_target is not None:
            present = self.state()
            action = present + np.clip(action - present, -self.max_relative_target, self.max_relative_target)
        self.data.ctrl[:6] = np.clip(self.joint_map.to_sim(action), self.ctrl_low, self.ctrl_high)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        jar = self.data.xpos[self.jar_body]
        self.jar_max_lift = max(self.jar_max_lift, float(jar[2] - self.jar_start[2]))
        self.touched = self.touched or self.gripper_touching_jar()
        self._on_book_steps = self._on_book_steps + 1 if self.jar_resting_on_book() else 0
        return self.observation(image=False)

    # ------------------------------------------------------------- observation
    def state(self) -> np.ndarray:
        return self.joint_map.to_lerobot(self.data.qpos[:6])

    def observation(self, image: bool = True) -> dict:
        obs = {"state": self.state()}
        if image and self.render_enabled:
            obs["image"] = self.render()
        return obs

    def render(self) -> np.ndarray:
        """1280x720 RGB uint8: sim arm, book and jar over the real plate, with sim shadows."""
        m, d, r = self.model, self.data, self.renderer
        mat_rgba = m.geom_rgba[self.mat_geom].copy()
        group = m.geom_group[self.mat_geom]
        m.geom_rgba[self.mat_geom] = [1, 1, 1, 1]
        m.geom_group[self.mat_geom] = 0

        r.update_scene(d, "front")
        color = r.render().astype(np.float32) / 255.0
        r.enable_segmentation_rendering()
        r.update_scene(d, "front")
        seg = r.render()
        r.disable_segmentation_rendering()

        castshadow = m.light_castshadow.copy()
        m.light_castshadow[:] = 0
        r.update_scene(d, "front")
        lit = r.render().astype(np.float32) / 255.0
        m.light_castshadow[:] = castshadow
        m.geom_rgba[self.mat_geom] = mat_rgba
        m.geom_group[self.mat_geom] = group

        is_geom = seg[:, :, 1] == GEOM_TYPE
        geom = seg[:, :, 0]
        drawn = is_geom & self.drawn_lut[geom]
        mat = is_geom & (geom == self.mat_geom)

        shade = np.ones((HEIGHT, WIDTH), np.float32)
        lum = color.mean(axis=2)
        lum_lit = np.maximum(lit.mean(axis=2), 1e-3)
        shade[mat] = np.clip(lum[mat] / lum_lit[mat], 0.45, 1.0)
        shade = cv2.GaussianBlur(shade, (0, 0), 3)

        out = self.plate * shade[:, :, None]
        # Soften the silhouette edge so the arm does not look cut out.
        alpha = cv2.GaussianBlur(drawn.astype(np.float32), (0, 0), 0.8)[:, :, None]
        out = out * (1 - alpha) + color * alpha

        dx, dy, scale, gain = self._image_jitter
        if (dx, dy, scale) != (0.0, 0.0, 1.0):
            affine = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), 0.0, scale)
            affine[:, 2] += (dx, dy)
            out = cv2.warpAffine(out, affine, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT)
        return np.clip(out * gain * 255.0, 0, 255).astype(np.uint8)

    # ----------------------------------------------------------------- success
    def _contacts(self):
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            yield c.geom1, c.geom2

    def gripper_touching_jar(self) -> bool:
        for g1, g2 in self._contacts():
            if (g1 in self.jar_geoms and g2 in self.gripper_geoms) or (g2 in self.jar_geoms and g1 in self.gripper_geoms):
                return True
        return False

    def jar_on_book_footprint(self) -> bool:
        jar = self.data.xpos[self.jar_body]
        book_pos = self.data.xpos[self.book_body]
        book_rot = self.data.xmat[self.book_body].reshape(3, 3)
        local = book_rot.T @ (jar - book_pos)
        half = self.book_size[:2] / 2
        return bool(np.all(np.abs(local[:2]) <= half))

    def jar_resting_on_book(self) -> bool:
        if not self.jar_on_book_footprint() or self.gripper_touching_jar():
            return False
        touching_book = any(
            (g1 in self.jar_geoms and g2 in self.book_geoms) or (g2 in self.jar_geoms and g1 in self.book_geoms)
            for g1, g2 in self._contacts()
        )
        speed = np.linalg.norm(self.data.qvel[self.jar_dof:self.jar_dof + 3])
        return touching_book and speed < 0.02

    def success(self, hold_steps: int = CONTROL_HZ) -> bool:
        """The jar has rested on the book, released and still, for ``hold_steps`` control steps."""
        return self._on_book_steps >= hold_steps

    def outcome(self) -> str:
        jar = self.data.xpos[self.jar_body]
        if self.success():
            return "success"
        if jar[2] < -0.02:
            return "jar_off_table"
        if not self.touched:
            return "never_touched"
        if self.jar_max_lift < 0.01:
            return "touched_not_lifted"
        if self.gripper_touching_jar() and jar[2] - self.jar_start[2] > 0.01:
            return "still_holding"
        if self.jar_on_book_footprint():
            return "on_book_not_settled"
        return "dropped_off_book"

    def metrics(self) -> dict:
        jar = self.data.xpos[self.jar_body]
        book = self.data.xpos[self.book_body]
        return {
            "outcome": self.outcome(),
            "success": self.success(),
            "steps": self.steps,
            "touched": self.touched,
            "jar_max_lift_m": round(self.jar_max_lift, 4),
            "jar_final_xyz": [round(float(v), 4) for v in jar],
            "jar_to_book_xy_m": round(float(np.linalg.norm(jar[:2] - book[:2])), 4),
        }
