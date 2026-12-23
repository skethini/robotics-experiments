"""Vaseline-on-the-ramp task in the MuJoCo twin, with the cameras and units of the so101-vaseline-tape demos.

Success is the real rule: the pot is let go and lands on the ramp with all of it uphill of the tape.
Hovering does not count, and it may roll back down afterwards.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from so101_camera import CROP
from so101_sim import ramp_scene as scene
from so101_sim.scene import HEIGHT, WIDTH

CONTROL_HZ = 30
PHYSICS_DT = 1.0 / 450.0
DEMOS = json.loads((scene.RAMP_ASSETS / "demo_poses.json").read_text())
# On the real arm the motor keeps turning after the jaws stop on the pot, because the plastic fingers and
# gears give. Over the 50 demos the reading is 0.64 * command + 7.5, so this share of the squeeze shows.
SQUEEZE_SHOWN = 0.64
# Replaying real commands here showed two more differences, so both are added: the real arm follows its
# command 4 frames later (the sim alone took 1), and joints settle a little off it, mostly the elbow.
ACTION_DELAY = 3
SETTLE_OFFSET = np.array([0.0, 0.5, 2.7, 0.0, -0.5, 0.0])
# Start pose with the wrist camera looking down on the ramp and mat. From the demos' own start pose it sees
# 5% of the places the pot can be; from here 61%, with every part of the arm 11 cm clear of mat and ramp.
LOOK = np.array([-4.0, -52.5, 21.5, 98.0, -85.0, 0.7])
GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)


@dataclass
class Randomization:
    """Spread per episode. Roll drift, camera shift and pot spots are what the 50 demos show; looks are wider."""

    jar_xy_m: float = 0.02
    on_ramp: float = 0.15           # share of episodes that start with the pot on the ramp below the tape
    start_state: float = 3.0        # LeRobot units
    roll_drift_deg: float = 9.0     # the wrist-roll zero moved this much between recording sessions
    joint_zero_deg: float = 0.7
    front_shift_px: tuple = (1.5, (-3.0, 8.0))  # x sigma, y range
    wrist_cam_deg: float = 1.5
    brightness: float = 0.12
    tint: float = 0.05
    wrist_brightness: float = 0.25
    wrist_tint: float = 0.10
    light_m: float = 0.35
    friction: float = 0.25
    # Everything below is off by default, so seeds give the same episodes as before; wide() turns it on.
    anywhere: float = 0.0           # share of mat episodes with the pot anywhere in reach, not near a demo's spot
    look_start: float = 0.0         # share of episodes that start from LOOK instead of a demo's start pose
    recovery: float = 0.0           # share of episodes that start just after a failed grasp
    extra: bool = False             # vary colours, camera pose, blur, motor lag and sag as well (not pot weight: it made the physics unstable)

    @classmethod
    def wide(cls) -> "Randomization":
        """For demos meant to be mixed with real ones: more pot spots, more looks, and recoveries."""
        return cls(jar_xy_m=0.03, on_ramp=0.25, start_state=4.0, wrist_cam_deg=2.0, brightness=0.2, tint=0.08,
                   wrist_brightness=0.35, wrist_tint=0.12, front_shift_px=(4.0, (-8.0, 12.0)),
                   anywhere=0.6, look_start=0.8, recovery=0.4, extra=True)


class RampEnv:
    def __init__(self, render: bool = True, randomization: Randomization | None = None):
        self.rand = randomization or Randomization()
        self.model = scene.build_spec().compile()
        self.model.opt.timestep = PHYSICS_DT
        self.data = mujoco.MjData(self.model)
        self.substeps = round(1.0 / (CONTROL_HZ * PHYSICS_DT))
        self.joint_map = scene.joint_map()
        self.offset0 = self.joint_map.offset.copy()
        m = self.model
        self.jar_body = m.body("jar").id
        self.jar_qpos, self.jar_dof = m.joint("jar").qposadr[0], m.joint("jar").dofadr[0]
        self.jar_geoms = {m.geom(n).id for n in ("jar_base", "jar_lid")}
        self.jar_drawn = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.jar_body]
        self.wedge_geoms = {m.geom(f"wedge_{w}").id for w in ("front", "back")}
        base = m.body("base").id
        self.robot_geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == base]
        self.robot_set = set(self.robot_geoms)
        self.mat = m.geom("mat").id
        self.robot_mats = sorted({int(m.geom_matid[g]) for g in self.robot_geoms if m.geom_matid[g] >= 0
                                  and m.mat_rgba[m.geom_matid[g], :3].min() > 0.5})
        self.emission0 = m.mat_emission[self.robot_mats].copy()
        self.base_bodies = {base, m.body("shoulder").id}
        self.moving_jaw, self.fixed_jaw = m.body("moving_jaw_so101_v1").id, m.body("gripper").id
        self.jar_verts = self._jar_verts()
        self.ctrl_low, self.ctrl_high = m.actuator_ctrlrange.T.copy()
        self.colour0 = m.mat_rgba.copy()
        self.wrist_pos0, self.fovy0 = m.cam_pos[m.camera("wrist_cam").id].copy(), m.cam_fovy.copy()
        self.light0, self.friction0 = m.light_pos.copy(), m.geom_friction.copy()
        self.wrist_cam = m.camera("wrist_cam").id
        self.wrist_quat0, self.diffuse0 = m.cam_quat[self.wrist_cam].copy(), m.light_diffuse.copy()
        for name in ("wrist_camera_pcb", "wrist_camera_lens"):  # the wrist camera must not film its own housing
            m.geom_group[m.geom(name).id] = 5
        self._force = np.zeros(6)
        self.render_enabled = render
        if render:
            plate = cv2.imread(str(scene.RAMP_ASSETS / "plate.png"))[..., ::-1].astype(np.float32) / 255
            # Shifting the photo would pull in its border, so keep only the crop and pad it.
            x, y, w, h = CROP["x"], CROP["y"], CROP["width"], CROP["height"]
            self.box = (slice(y, y + h), slice(x, x + w))
            self.plate = plate[self.box]
            self.renderer = mujoco.Renderer(m, HEIGHT, WIDTH)
            self.small_renderer = mujoco.Renderer(m, HEIGHT // 4, WIDTH // 4)  # for the shadows
            assert not any(v % 4 for v in (x, y, w, h))
            self.small_box = (slice(y // 4, (y + h) // 4), slice(x // 4, (x + w) // 4))
            self.front_opt, self.wrist_opt = mujoco.MjvOption(), mujoco.MjvOption()
            self.front_opt.geomgroup[:] = [1, 1, 1, 0, 0, 1]
            self.wrist_opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
            self.drawn_lut = np.zeros(m.ngeom + 1, bool)
            self.drawn_lut[self.robot_geoms + self.jar_drawn] = True
            self.surface_lut = np.zeros(m.ngeom + 1, bool)
            self.surface_lut[[m.geom("mat").id] + [g for g in range(m.ngeom) if m.geom(g).name.startswith("wedge")]] = True
        self.reset(0)

    def _jar_verts(self) -> np.ndarray:
        m, out = self.model, []
        for g in self.jar_geoms:
            mesh = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, m.geom_quat[g])
            out.append(v @ rot.reshape(3, 3).T + m.geom_pos[g])
        return np.concatenate(out)

    # ------------------------------------------------------------------ episode
    def _sample_jar(self) -> tuple[np.ndarray, np.ndarray]:
        """Pot centre and quaternion, resting on the mat or on the lower part of the ramp."""
        rng = self.rng
        on_ramp = rng.random() < self.rand.on_ramp
        while True:
            if on_ramp:
                which = ("front", "back")[rng.integers(2)]
                origin, rot = scene.wedge_frame(which)
                tape_low = scene.tape_local_x(which)[1]
                local = np.array([rng.uniform(-scene.RAMP_L / 2 + 0.03, tape_low - 0.03), rng.uniform(-0.055, 0.055)])
                tilt = scene.SLOPE
                normal = rot @ np.array([-np.sin(tilt), 0, np.cos(tilt)])
                pos = origin + rot @ np.array([*local, scene.surface_height(local[0])]) + normal * (scene.JAR_THICK / 2 + 0.001)
                surface = rot @ np.array([[np.cos(tilt), 0, -np.sin(tilt)], [0, 1, 0], [np.sin(tilt), 0, np.cos(tilt)]])
            else:
                if self.rand.anywhere and rng.random() < self.rand.anywhere:
                    demo, side = {"g_on": None}, 0.27
                    xy = np.array([rng.uniform(0.0, 0.36), rng.uniform(-side, side)])
                else:
                    demo, side = DEMOS[rng.integers(len(DEMOS))], 0.21
                    xy = np.array(demo["grasp_mid"][:2]) + rng.normal(0, self.rand.jar_xy_m, 2)
                if demo["g_on"] or scene.locate(xy) or any(scene.locate(xy + d) for d in 0.028 * np.array([[1, 0], [0, 1], [0, -1], [.7, .7], [.7, -.7]])):
                    continue
                reach = np.hypot(*xy)
                if reach < 0.10 or reach > 0.36 or (xy[0] < 0.09 and abs(xy[1]) < 0.09) or abs(xy[1]) > side or xy[0] < 0:
                    continue
                pos, surface = np.array([*xy, scene.MAT_Z + scene.JAR_THICK / 2 + 0.001]), np.eye(3)
            yaw, flip = rng.uniform(0, 2 * np.pi), rng.integers(2) * np.pi
            c, s, cf, sf = np.cos(yaw), np.sin(yaw), np.cos(flip), np.sin(flip)
            rot_jar = surface @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cf, -sf], [0, sf, cf]])
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rot_jar.ravel())
            return pos, quat

    def reset(self, seed: int, jar: tuple | None = None, start_state=None) -> dict:
        self.rng = rng = np.random.default_rng(seed)
        r, m, d = self.rand, self.model, self.data
        mujoco.mj_resetData(m, d)
        self.joint_map.offset[:] = self.offset0 + rng.normal(0, r.joint_zero_deg, 5)
        self.joint_map.offset[4] = self.offset0[4] + rng.uniform(-r.roll_drift_deg, r.roll_drift_deg)
        m.geom_friction[:] = self.friction0 * np.array([rng.uniform(1 - r.friction, 1 + r.friction), 1, 1])

        pos, quat = jar if jar is not None else self._sample_jar()
        look = bool(r.look_start) and rng.random() < r.look_start

        def sample_start():
            pose = LOOK if look else np.array(DEMOS[rng.integers(len(DEMOS))]["start"])
            return pose + np.append(rng.normal(0, r.start_state, 5), 0)

        if start_state is None:
            start = sample_start()
        else:
            start = np.array(start_state, float)
        start[5] = max(0.0, start[5])
        a = self.jar_qpos
        d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = pos, quat
        for attempt in range(40):
            d.qpos[:6] = d.ctrl[:6] = np.clip(self.joint_map.to_sim(start), self.ctrl_low, self.ctrl_high)
            mujoco.mj_forward(m, d)
            if start_state is not None or not self._arm_touches_scene():
                break
            start = sample_start()
            start[5] = max(0.0, start[5])

        m.light_pos[:] = self.light0 + rng.uniform(-r.light_m, r.light_m, self.light0.shape) * [1, 1, 0.5]
        m.light_diffuse[:] = self.diffuse0 * rng.uniform(0.75, 1.2, (len(self.diffuse0), 1))
        axis = rng.normal(size=3)
        tilt, q = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(tilt, axis / np.linalg.norm(axis), np.deg2rad(rng.normal(0, r.wrist_cam_deg)))
        mujoco.mju_mulQuat(q, self.wrist_quat0, tilt)
        m.cam_quat[self.wrist_cam] = q
        self.look = dict(
            shift=(rng.normal(0, r.front_shift_px[0]), rng.uniform(*r.front_shift_px[1])),
            gain=(1 + rng.uniform(-r.brightness, r.brightness)) * (1 + rng.uniform(-r.tint, r.tint, 3)),
            arm_gain=rng.uniform(0.92, 1.12),
            wrist_gain=1.35 * (1 + rng.uniform(-r.wrist_brightness, r.wrist_brightness)) * (1 + rng.uniform(-r.wrist_tint, r.wrist_tint, 3)),
            wrist_gamma=rng.uniform(0.8, 1.15), wrist_blur=rng.uniform(0.6, 1.6),
            noise=rng.uniform(0.004, 0.015), vignette=rng.uniform(0, 0.25),
            sag=rng.uniform(0.02, 0.22), cable=rng.random() < 0.9,
            turn=0.0, zoom=1.0, front_gamma=1.0, front_blur=0.0, front_noise=0.0, shadow=1.0,
        )
        m.mat_rgba[:] = self.colour0
        m.cam_pos[self.wrist_cam], m.cam_fovy[:] = self.wrist_pos0, self.fovy0
        if r.extra:
            self._vary_more()
        mujoco.mj_forward(m, d)
        for _ in range(int(0.3 / PHYSICS_DT)):
            mujoco.mj_step(m, d)
        self.settle, delay = SETTLE_OFFSET * rng.uniform(0.6, 1.4), ACTION_DELAY
        if r.extra:
            self.settle = self.settle + np.append(rng.normal(0, 0.5, 5), 0)
            delay = int(rng.integers(ACTION_DELAY - 1, ACTION_DELAY + 2))
        self.command = self.joint_map.to_lerobot(d.ctrl[:6]) - self.settle
        self.pending = [self.command.copy() for _ in range(delay)]
        self.gripped, self.squeeze = False, 0.0
        self.start_scoring()
        return self.observation(image=False)

    def start_scoring(self) -> None:
        """Count the outcome from now on. Recovery demos call it again once the failed grasp is over."""
        self.jar_start = self.data.xpos[self.jar_body].copy()
        self.max_lift, self.steps = 0.0, 0
        self.held = self.success = False
        self.ramp_force = 0.0  # hardest push of the arm on the ramp, N
        self.landing = None

    def _vary_more(self) -> None:
        rng, m = self.rng, self.model
        for i in range(m.nmat):
            m.mat_rgba[i, :3] = np.clip(self.colour0[i, :3] * rng.uniform(0.85, 1.18) * rng.uniform(0.93, 1.07, 3), 0, 1.3)
        m.cam_pos[self.wrist_cam] = self.wrist_pos0 + rng.normal(0, 0.0015, 3)
        m.cam_fovy[self.wrist_cam] = self.fovy0[self.wrist_cam] + rng.normal(0, 1.0)
        self.look.update(turn=rng.normal(0, 0.5), zoom=1 + rng.normal(0, 0.012), front_gamma=rng.uniform(0.8, 1.25),
                         front_blur=rng.uniform(0, 1.2), front_noise=rng.uniform(0, 0.012), shadow=rng.uniform(0.5, 1.3))

    def _arm_touches_scene(self) -> bool:
        """Arm against the mat, ramp or pot, leaving out the base, which rests on the mat."""
        for i in range(self.data.ncon):
            g1, g2 = self.data.contact[i].geom1, self.data.contact[i].geom2
            if (g1 in self.robot_set) != (g2 in self.robot_set):
                arm, other = (g1, g2) if g1 in self.robot_set else (g2, g1)
                if other != self.mat or self.model.geom_bodyid[arm] not in self.base_bodies:
                    return True
        return False

    def step(self, action) -> dict:
        self.pending.append(np.array(action, float))
        self.command = self.pending.pop(0)
        self.data.ctrl[:6] = np.clip(self.joint_map.to_sim(self.command + self.settle), self.ctrl_low, self.ctrl_high)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            self._track()
        self.squeeze += 0.25 * (float(self.gripped) - self.squeeze)
        self.steps += 1
        return self.observation(image=False)

    def _track(self) -> None:
        touching_arm = touching_ramp = touching_mat = False
        jaws = set()
        for i in range(self.data.ncon):
            g1, g2 = self.data.contact[i].geom1, self.data.contact[i].geom2
            if g1 in self.robot_set and g2 in self.wedge_geoms or g2 in self.robot_set and g1 in self.wedge_geoms:
                mujoco.mj_contactForce(self.model, self.data, i, self._force)
                self.ramp_force = max(self.ramp_force, float(self._force[0]))
            if g1 in self.jar_geoms or g2 in self.jar_geoms:
                other = g2 if g1 in self.jar_geoms else g1
                touching_arm |= other in self.robot_set
                jaws.add(int(self.model.geom_bodyid[other]))
                touching_ramp |= other in self.wedge_geoms
                touching_mat |= other not in self.robot_set and other not in self.wedge_geoms
        self.gripped = self.moving_jaw in jaws and self.fixed_jaw in jaws
        lift = float(self.data.xpos[self.jar_body][2] - self.jar_start[2])
        self.max_lift = max(self.max_lift, lift)
        if touching_arm and not touching_ramp and not touching_mat and lift > 0.03:
            self.held = True
        if self.held and self.landing is None and not touching_arm and (touching_ramp or touching_mat):
            self.landing = "above_tape" if touching_ramp and self.above_tape() else "below_tape" if touching_ramp else "off_ramp"
            self.success = self.landing == "above_tape"

    def above_tape(self) -> bool:
        """Every point of the pot is over a wedge's length and uphill of the tape's upper edge."""
        pts = self.jar_verts @ self.data.xmat[self.jar_body].reshape(3, 3).T + self.data.xpos[self.jar_body]
        found = scene.locate(self.data.xpos[self.jar_body])
        if found is None:
            return False
        origin, rot = scene.wedge_frame(found[0])
        local_x = (pts[:, :2] - origin[:2]) @ rot[:2, 0]
        return bool(local_x.min() >= scene.tape_local_x(found[0])[0])

    def unstable(self) -> bool:
        """The physics blew up at some point, which makes MuJoCo reset the scene without saying so."""
        w = mujoco.mjtWarning
        return any(self.data.warning[k].number for k in (w.mjWARN_BADQPOS, w.mjWARN_BADQVEL, w.mjWARN_BADQACC))

    def outcome(self) -> str:
        if self.unstable():
            return "unstable"
        if self.success:
            return "success"
        if not self.held:
            return "not_picked_up" if self.max_lift < 0.03 else "slipped"
        return self.landing or "still_holding"

    # ------------------------------------------------------------- observation
    def state(self) -> np.ndarray:
        state = self.joint_map.to_lerobot(self.data.qpos[:6])
        command = max(0.0, self.command[5])
        if state[5] > command:
            state[5] -= self.squeeze * SQUEEZE_SHOWN * (state[5] - command)
        return state

    def observation(self, image: bool = True) -> dict:
        obs = {"state": self.state()}
        if image and self.render_enabled:
            obs["front"], obs["wrist"] = self.render_front(), self.render_wrist()
        return obs

    def _draw(self, camera, option) -> np.ndarray:
        self.renderer.update_scene(self.data, camera, option)
        return self.renderer.render()

    def _pixel(self, point) -> np.ndarray:
        m, d, cam = self.model, self.data, self.model.camera("front").id
        local = (point - d.cam_xpos[cam]) @ d.cam_xmat[cam].reshape(3, 3)
        focal = HEIGHT / 2 / np.tan(np.deg2rad(m.cam_fovy[cam]) / 2)
        return np.array([WIDTH / 2 - focal * local[0] / local[2] - CROP["x"], HEIGHT / 2 + focal * local[1] / local[2] - CROP["y"]])

    def render_front(self) -> np.ndarray:
        """The cropped front image, 800x672 RGB: sim arm and pot over the real photo, with sim shadows on it."""
        m, r = self.model, self.renderer
        color = self._draw("front", self.front_opt)[self.box].copy()
        r.enable_segmentation_rendering()
        seg = self._draw("front", self.front_opt)[self.box]
        r.disable_segmentation_rendering()
        cast = m.light_castshadow.copy()
        m.light_castshadow[:] = 0
        self.small_renderer.update_scene(self.data, "front", self.front_opt)
        lit = self.small_renderer.render()[self.small_box]
        m.light_castshadow[:] = cast

        geom, is_geom = seg[..., 0], seg[..., 1] == GEOM_TYPE
        drawn, surface = is_geom & self.drawn_lut[geom], is_geom & self.surface_lut[geom]
        # Shadows end up blurred, because the room light is soft, so a quarter of the pixels is enough for them.
        shadowed = cv2.resize(color, (lit.shape[1], lit.shape[0]), interpolation=cv2.INTER_AREA)
        small = [v.astype(np.float32).mean(2) / 255 + 0.02 for v in (shadowed, lit)]
        shade = np.where(surface[::4, ::4], np.clip(small[0] / small[1], 0.55, 1), 1).astype(np.float32)
        shade = 1 - self.look["shadow"] * (1 - cv2.GaussianBlur(shade, (0, 0), 7 / 4))
        shade = cv2.resize(shade, (CROP["width"], CROP["height"]), interpolation=cv2.INTER_LINEAR)
        out = self.plate * shade[..., None]
        if drawn.any():  # blend only the box that holds the arm and the pot
            ys, xs = np.where(drawn.any(1))[0], np.where(drawn.any(0))[0]
            box = slice(max(0, ys[0] - 4), ys[-1] + 5), slice(max(0, xs[0] - 4), xs[-1] + 5)
            alpha = cv2.GaussianBlur(drawn[box].astype(np.float32), (0, 0), 0.8)[..., None]
            out[box] = out[box] * (1 - alpha) + np.clip(color[box] * np.float32(self.look["arm_gain"] / 255), 0, 1) * alpha
        if self.look["cable"]:
            self._draw_cable(out)
        look = self.look
        warp = cv2.getRotationMatrix2D((CROP["width"] / 2, CROP["height"] / 2), look["turn"], look["zoom"])
        warp[:, 2] += look["shift"]
        out = cv2.warpAffine(out, warp, (CROP["width"], CROP["height"]), borderMode=cv2.BORDER_REPLICATE)
        if look["front_blur"] > 0.3:
            out = cv2.GaussianBlur(out, (0, 0), look["front_blur"])
        if look["front_noise"]:
            out += self._grain(look["front_noise"])[:CROP["height"], :CROP["width"]]
        return self._tone(np.clip(out * 255, 0, 255).astype(np.uint8), look["gain"], look["front_gamma"])

    @staticmethod
    def _tone(image, gain, gamma) -> np.ndarray:
        """Per-channel gain then gamma, by table."""
        level = np.arange(256)[:, None] / 255
        table = np.clip(np.clip(level * gain, 0, 1) ** gamma * 255, 0, 255).astype(np.uint8)
        return cv2.LUT(image, table[:, None, :])

    def _draw_cable(self, out) -> None:
        """The wrist camera's black cable, which runs to the lower right of the picture."""
        a = self._pixel(self.data.geom("wrist_camera_pcb").xpos)
        b = np.array([757.0, 655.0])
        mid = (a + b) / 2 + [0, self.look["sag"] * np.linalg.norm(b - a) * 0.5]
        t = np.linspace(0, 1, 30)[:, None]
        curve = (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * b
        cv2.polylines(out, [np.round(curve * 16).astype(np.int32)], False, (0.07, 0.07, 0.08), 3, cv2.LINE_AA, 4)

    def render_wrist(self) -> np.ndarray:
        """The wrist camera's full 1280x720 RGB frame."""
        m = self.model
        m.mat_emission[self.robot_mats] = 0.35  # so close to the lens, the white fingers come out overexposed
        out = self._draw("wrist_cam", self.wrist_opt)
        m.mat_emission[self.robot_mats] = self.emission0
        look = self.look
        out = cv2.GaussianBlur(out, (0, 0), look["wrist_blur"])
        out = self._tone(out, look["wrist_gain"], look["wrist_gamma"]).astype(np.float32)
        out *= self._vignette(look["vignette"])
        out += self._grain(255 * look["noise"])
        return np.clip(out, 0, 255, out=out).astype(np.uint8)

    def _vignette(self, strength: float) -> np.ndarray:
        if getattr(self, "_vig", None) is None:
            y, x = np.mgrid[-1:1:HEIGHT * 1j, -1:1:WIDTH * 1j]
            self._vig = ((x ** 2 + y ** 2) / 2).astype(np.float32)[..., None]
        return 1 - np.float32(strength) * self._vig

    def _grain(self, sigma: float) -> np.ndarray:
        if getattr(self, "_noise", None) is None:
            self._noise = np.random.default_rng(0).normal(0, 1, (HEIGHT + 64, WIDTH + 64, 1)).astype(np.float32)
        i, j = (self.steps * 37) % 64, (self.steps * 23) % 64
        return np.float32(sigma) * self._noise[i:i + HEIGHT, j:j + WIDTH]
