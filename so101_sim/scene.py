"""Build the MuJoCo scene: SO-101 on the mat, the book, the Vaseline jar, the front camera.

World frame is the robot base frame of the Menagerie model: +Z up, the mat top
at z = 0. The table, mat and walls are not rendered. They come from the real
background plate (see ``plate.py``). Only the arm, the book and the jar are drawn
and composited over it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
ROBOT_XML = ASSETS / "so101" / "so101.xml"
CAMERA_PATH = ASSETS / "camera.json"
BOOK_TEXTURE = ASSETS / "book_cover.png"

WIDTH, HEIGHT = 1280, 720

# Printed parts on this arm are white, motors are black.
PRINTED_RGBA = (0.93, 0.93, 0.91, 1.0)
MOTOR_RGBA = (0.06, 0.06, 0.06, 1.0)
WRIST_ROLL_LIMIT = np.deg2rad(200.0)


@dataclass
class CameraParams:
    pos: list[float] = field(default_factory=lambda: [0.55, -0.35, 0.45])
    quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])  # w x y z, MuJoCo camera frame
    fovy: float = 60.0

    @classmethod
    def load(cls, path: Path = CAMERA_PATH) -> "CameraParams":
        if not path.is_file():
            return cls()
        data = json.loads(path.read_text())
        return cls(pos=list(data["pos"]), quat=list(data["quat"]), fovy=float(data["fovy"]))

    def save(self, path: Path = CAMERA_PATH, **extra) -> None:
        path.write_text(json.dumps({**asdict(self), **extra}, indent=2) + "\n")


def camera_matrices(camera: CameraParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(camera.quat, float))
    cam_to_world = mat.reshape(3, 3)  # columns: camera x (right), y (up), z (backward)
    focal = (HEIGHT / 2) / np.tan(np.deg2rad(camera.fovy) / 2)
    return cam_to_world, np.asarray(camera.pos, float), np.array([focal, WIDTH / 2, HEIGHT / 2])


def project(camera: CameraParams, points: np.ndarray) -> np.ndarray:
    rot, pos, (focal, cx, cy) = camera_matrices(camera)
    local = (points - pos) @ rot
    depth = -local[:, 2]
    return np.stack([cx + focal * local[:, 0] / depth, cy - focal * local[:, 1] / depth], axis=1)


def unproject_to_plane(camera: CameraParams, pixels: np.ndarray, z: float) -> np.ndarray:
    rot, pos, (focal, cx, cy) = camera_matrices(camera)
    pixels = np.atleast_2d(pixels).astype(float)
    rays_cam = np.stack([(pixels[:, 0] - cx) / focal, -(pixels[:, 1] - cy) / focal, -np.ones(len(pixels))], axis=1)
    rays = rays_cam @ rot.T
    t = (z - pos[2]) / rays[:, 2]
    return pos + rays * t[:, None]


@dataclass
class SceneConfig:
    camera: CameraParams = field(default_factory=CameraParams.load)
    # "Radically Happy" paperback, measured from the frames against the arm.
    book_size: tuple[float, float, float] = (0.229, 0.152, 0.022)  # x, y, z full lengths, m
    book_pos: tuple[float, float] = (0.20, -0.10)
    book_yaw: float = 0.0
    # Vaseline Lip Therapy tin: pink lid over a navy base. The radius matches both the lid's
    # width in the frames (about 33 mm) and where the real gripper stalls on it (about 18/100,
    # a 30 mm jaw gap in the model).
    jar_radius: float = 0.0165
    jar_height: float = 0.026
    jar_mass: float = 0.03
    book_texture: Path | None = None


def _recolor_robot(spec: mujoco.MjSpec) -> None:
    for material in spec.materials:
        material.rgba = MOTOR_RGBA if material.name.startswith("sts3215") else PRINTED_RGBA


def _remove_wrist_camera(spec: mujoco.MjSpec) -> None:
    # This arm has no wrist camera. Its mount would change the gripper silhouette.
    body = spec.body("camera_mount")
    if body is not None:
        spec.delete(body)


def _free_wrist_roll(spec: mujoco.MjSpec) -> None:
    # This arm's wrist roll is calibrated over the full encoder turn (range 0-4095), and the
    # training data reaches -179 degrees. The Menagerie limit of -157 degrees would clip it.
    spec.joint("wrist_roll").range = [-WRIST_ROLL_LIMIT, WRIST_ROLL_LIMIT]
    spec.actuator("wrist_roll").ctrlrange = [-WRIST_ROLL_LIMIT, WRIST_ROLL_LIMIT]


def build_spec(config: SceneConfig | None = None) -> mujoco.MjSpec:
    config = config or SceneConfig()
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    _recolor_robot(spec)
    _remove_wrist_camera(spec)
    _free_wrist_roll(spec)

    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.quality.shadowsize = 4096

    world = spec.worldbody
    # Mat top. Invisible; the plate draws it.
    world.add_geom(
        name="mat",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0, 0, 0, 0],
        friction=[1.0, 0.005, 0.0001],
        group=3,
    )
    world.add_light(name="room", pos=[0.4, 0.6, 1.6], dir=[-0.2, -0.4, -1.0], diffuse=[0.55, 0.55, 0.52], castshadow=True)
    world.add_light(name="fill", pos=[0.9, -0.6, 1.2], dir=[-0.6, 0.4, -1.0], diffuse=[0.2, 0.2, 0.2], castshadow=False)

    texture_path = config.book_texture if config.book_texture is not None else BOOK_TEXTURE
    book_material = "book"
    if texture_path.is_file():
        spec.add_texture(name="book_cover", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(texture_path))
        material = spec.add_material(name=book_material, specular=0.1)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "book_cover"
    else:
        spec.add_material(name=book_material, rgba=[0.12, 0.2, 0.38, 1.0])
    spec.add_material(name="book_edge", rgba=[0.9, 0.88, 0.82, 1.0])

    sx, sy, sz = config.book_size
    book = world.add_body(name="book", pos=[*config.book_pos, 0.0], euler=[0, 0, config.book_yaw])
    # Pages: cream sides. Cover: a thin textured slab on top.
    book.add_geom(name="book_pages", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, (sz - 0.001) / 2],
                  pos=[0, 0, (sz - 0.001) / 2], material="book_edge", friction=[0.8, 0.005, 0.0001])
    book.add_geom(name="book_cover", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, 0.0005],
                  pos=[0, 0, sz - 0.0005], material=book_material, friction=[0.8, 0.005, 0.0001])

    spec.add_material(name="jar_lid", rgba=[0.93, 0.36, 0.45, 1.0], specular=0.4, shininess=0.6)
    spec.add_material(name="jar_base", rgba=[0.1, 0.12, 0.3, 1.0], specular=0.3)
    r, h = config.jar_radius, config.jar_height
    jar = world.add_body(name="jar", pos=[0.25, 0.08, h / 2])
    jar.add_freejoint(name="jar")
    # Rolling friction (condim 6) so a tipped tin stops instead of rolling off the table, and a
    # stiff contact so a jaw pressing down cannot push a 30 g tin into the mat.
    jar_contact = dict(friction=[1.2, 0.005, 0.002], condim=6, solref=[0.005, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    jar.add_geom(name="jar_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h * 0.25],
                 pos=[0, 0, -h * 0.25], material="jar_base", mass=config.jar_mass / 2, **jar_contact)
    jar.add_geom(name="jar_lid", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h * 0.25],
                 pos=[0, 0, h * 0.25], material="jar_lid", mass=config.jar_mass / 2, **jar_contact)

    world.add_camera(name="front", pos=config.camera.pos, quat=config.camera.quat, fovy=config.camera.fovy)
    return spec


def build_model(config: SceneConfig | None = None) -> mujoco.MjModel:
    return build_spec(config).compile()


def robot_geom_ids(model: mujoco.MjModel, include_base: bool = True) -> np.ndarray:
    """Visual geoms of the arm, for compositing and silhouette fitting."""
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    skip = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("world", "book", "jar")}
    ids = []
    for gid in range(model.ngeom):
        body = model.geom_bodyid[gid]
        if body in skip or model.geom_group[gid] >= 3:
            continue
        if not include_base and body == base:
            continue
        ids.append(gid)
    return np.array(ids, dtype=int)


def object_geom_ids(model: mujoco.MjModel) -> np.ndarray:
    return np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in ("book_pages", "book_cover", "jar_base", "jar_lid")
    ])
