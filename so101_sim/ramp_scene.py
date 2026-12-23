"""MuJoCo scene for the ramp task: SO-101, two foam wedges with a tape line, the Vaseline pot, both cameras.

World frame is the robot base frame, +Z up, as in ``scene.py``. Everything here was measured from the
so101-vaseline-tape demos and lives in ``assets/ramp/calibration.json``: the front camera (fitted to the
arm's outline), the joint zeros, the mat height and the wedges (fitted to their visible corners).

The front view draws only the arm and the pot over the real background photo. The wrist view has no
photo to draw over, so the mat, wedges, tape and walls are rendered there with textures cut from frames.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from so101_sim.joints import ARM_JOINTS, JointMap
from so101_sim.scene import ASSETS, HEIGHT, ROBOT_XML, WIDTH, _free_wrist_roll, _recolor_robot

RAMP_ASSETS = ASSETS / "ramp"
CAL = json.loads((RAMP_ASSETS / "calibration.json").read_text())
MAT_Z = CAL["mat_z"]
RAMP_L, RAMP_W, RAMP_HIGH, RAMP_LOW = CAL["ramp_size_L_W_H_h"]
SLOPE = float(np.arctan2(RAMP_HIGH - RAMP_LOW, RAMP_L))
# Tape edges along the wedge's length, as a fraction from the high end, read off the rectified photos.
TAPE = {"front": (0.415, 0.495), "back": (0.40, 0.485)}

# The pot lies on its broad side: axis along local x (lid at +x), width along y, thickness along z.
JAR_LENGTH, JAR_WIDTH, JAR_THICK, JAR_MASS = 0.034, 0.033, 0.0235, 0.014


def joint_map() -> JointMap:
    return JointMap(CAL["joint_offset_deg"], {name: 1 for name in ARM_JOINTS})


def wedge_frame(which: str) -> tuple[np.ndarray, np.ndarray]:
    """Base centre on the mat, and rotation whose x points uphill and y towards the front camera."""
    x, y, yaw = CAL[f"ramp_{which}"]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([x, y, MAT_Z]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def surface_height(local_x: float) -> float:
    """Height of a wedge's top above the mat at ``local_x`` (uphill, from the middle)."""
    return RAMP_LOW + (local_x / RAMP_L + 0.5) * (RAMP_HIGH - RAMP_LOW)


def locate(xy: np.ndarray) -> tuple[str, np.ndarray] | None:
    """The wedge under a world xy and the point's local x, y there. None off the ramp."""
    for which in ("front", "back"):
        origin, rot = wedge_frame(which)
        local = rot[:2, :2].T @ (np.asarray(xy[:2]) - origin[:2])
        if abs(local[0]) <= RAMP_L / 2 and abs(local[1]) <= RAMP_W / 2 + 0.003:
            return which, local
    return None


def tape_local_x(which: str) -> tuple[float, float]:
    """Local x of the tape's uphill and downhill edges."""
    uphill, downhill = TAPE[which]
    return RAMP_L * (0.5 - uphill), RAMP_L * (0.5 - downhill)


def _mesh(spec, name, vert, face, uv=None):
    mesh = spec.add_mesh(name=name)
    mesh.uservert = np.asarray(vert, float).ravel()
    mesh.userface = np.asarray(face, int).ravel()
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    if uv is not None:
        mesh.usertexcoord = np.asarray(uv, float).ravel()
        mesh.userfacetexcoord = np.asarray(face, int).ravel()


def _texture(spec, name, file, **material):
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(RAMP_ASSETS / file))
    spec.add_material(name=name, **material).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name


def _add_wedges(spec, world) -> None:
    spec.add_material(name="wedge", rgba=[0.14, 0.085, 0.095, 1], specular=0.1)
    L, W, H, h = RAMP_L / 2, RAMP_W / 2, RAMP_HIGH, RAMP_LOW
    vert = [(-L, -W, 0), (-L, W, 0), (L, W, 0), (L, -W, 0), (-L, -W, h), (-L, W, h), (L, W, H), (L, -W, H)]
    face = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6), (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7)]
    _mesh(spec, "wedge", vert, face)
    lift = 0.0003
    # Texture columns run downhill and rows run towards the camera. MuJoCo's v axis points up the image.
    top = [(L, -W, H + lift), (L, W, H + lift), (-L, W, h + lift), (-L, -W, h + lift), (0, 0, (H + h) / 2 - 0.001)]
    uv = [(0, 1), (0, 0), (1, 0), (1, 1), (0.5, 0.5)]
    top_face = [(0, 1, 2), (0, 2, 3), (1, 0, 4), (2, 1, 4), (3, 2, 4), (0, 3, 4)]
    _mesh(spec, "wedge_top", top, top_face, uv)
    for which in ("front", "back"):
        _texture(spec, f"top_{which}", f"ramp_top_{which}.png", specular=0.15)
        origin, _ = wedge_frame(which)
        body = world.add_body(name=f"wedge_{which}", pos=origin, euler=[0, 0, CAL[f"ramp_{which}"][2]])
        body.add_geom(name=f"wedge_{which}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="wedge", material="wedge",
                      friction=[0.9, 0.005, 0.0005])
        body.add_geom(name=f"wedge_top_{which}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="wedge_top",
                      material=f"top_{which}", contype=0, conaffinity=0)


def _add_surroundings(spec, world) -> None:
    """Bare floor beyond the mat's edges and the two walls behind it."""
    spec.add_material(name="floor", rgba=[0.80, 0.73, 0.70, 1])
    spec.add_material(name="wall", rgba=[0.80, 0.76, 0.70, 1])
    corners = np.array(CAL["mat_corners"])  # far corner, then clockwise in the photo: back edge, right edge, front
    centre = corners.mean(0)
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        along = (b - a) / np.linalg.norm(b - a)
        out = np.array([along[1], -along[0]])
        out *= np.sign(out @ (a - centre))
        mid, yaw = (a + b) / 2, float(np.arctan2(along[1], along[0]))
        common = dict(type=mujoco.mjtGeom.mjGEOM_BOX, euler=[0, 0, yaw], contype=0, conaffinity=0, group=2)
        world.add_geom(name=f"floor{i}", size=[0.8, 0.4, 0.0005], pos=[*(mid + out * 0.4), MAT_Z + 0.0005], material="floor", **common)
        if i in (0, 3):  # the two sides with walls
            world.add_geom(name=f"wall{i}", size=[0.8, 0.005, 0.4], pos=[*(mid + out * 0.012), MAT_Z + 0.4], material="wall", **common)


def _superellipse(a, b, n=40, power=2.8):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return np.c_[a * np.sign(c) * np.abs(c) ** (2 / power), b * np.sign(s) * np.abs(s) ** (2 / power)]


def _loft(sections):
    """Closed mesh through rings of (x, ring scale)."""
    ring = _superellipse(JAR_WIDTH / 2, JAR_THICK / 2)
    n = len(ring)
    vert = [(x, y * k, z * k) for x, k in sections for y, z in ring]
    vert += [(sections[0][0], 0, 0), (sections[-1][0], 0, 0)]
    face = []
    for r in range(len(sections) - 1):
        for i in range(n):
            a, b, c, d = r * n + i, r * n + (i + 1) % n, (r + 1) * n + i, (r + 1) * n + (i + 1) % n
            face += [(a, b, d), (a, d, c)]
    first, last = len(vert) - 2, len(vert) - 1
    end = (len(sections) - 1) * n
    for i in range(n):
        face += [(first, (i + 1) % n, i), (last, end + i, end + (i + 1) % n)]
    return vert, face


def _add_jar(spec, world) -> None:
    half = JAR_LENGTH / 2
    seam = half - 0.0118
    _mesh(spec, "jar_base", *_loft([(-half, 0.62), (-half + 0.0012, 0.76), (-half + 0.0045, 0.90), (-half + 0.009, 0.955), (seam, 0.97)]))
    _mesh(spec, "jar_lid", *_loft([(seam, 1.0), (half - 0.007, 1.0), (half - 0.0035, 0.93), (half - 0.001, 0.74), (half, 0.50)]))
    spec.add_material(name="jar_base", rgba=[0.93, 0.33, 0.38, 1], specular=0.5, shininess=0.6)
    spec.add_material(name="jar_lid", rgba=[0.07, 0.09, 0.36, 1], specular=0.4, shininess=0.5)
    spec.add_material(name="label_front", rgba=[0.95, 0.10, 0.36, 1], specular=0.3)
    spec.add_material(name="label_back", rgba=[0.88, 0.87, 0.86, 1], specular=0.2)
    jar = world.add_body(name="jar", pos=[0.15, 0.1, JAR_THICK / 2])
    jar.add_freejoint(name="jar")
    contact = dict(friction=[1.2, 0.01, 0.002], condim=6, solref=[0.005, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    for part in ("jar_base", "jar_lid"):
        jar.add_geom(name=part, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=part, material=part, mass=JAR_MASS / 2, **contact)
    decal = dict(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, contype=0, conaffinity=0, mass=0)
    b = JAR_THICK / 2
    jar.add_geom(name="label_front", size=[0.0078, 0.0110, 0.0006], pos=[-0.006, 0, b * 0.955], material="label_front", **decal)
    jar.add_geom(name="label_logo", size=[0.0021, 0.0052, 0.0006], pos=[-0.003, 0, b * 0.955 + 0.0004], material="jar_lid", **decal)
    jar.add_geom(name="label_back", size=[0.0085, 0.0120, 0.0006], pos=[-0.005, 0, -b * 0.955], material="label_back", **decal)
    for i, (x, y, half_y) in enumerate([(-0.0015, 0, 0.005), (-0.004, 0.001, 0.0055), (-0.0065, -0.001, 0.0045), (-0.009, 0.002, 0.003)]):
        jar.add_geom(name=f"label_text{i}", size=[0.0006, half_y, 0.0006], pos=[x, y, -b * 0.955 - 0.0003], rgba=[0.15, 0.15, 0.2, 1], **decal)


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    _recolor_robot(spec)
    _free_wrist_roll(spec)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = WIDTH, HEIGHT
    spec.visual.headlight.ambient = [0.40] * 3
    spec.visual.headlight.diffuse = [0.25] * 3
    spec.visual.headlight.specular = [0.0] * 3
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.005

    world = spec.worldbody
    _texture(spec, "mat", "mat_tile.png", texrepeat=[15, 15], texuniform=True, rgba=[1.2, 1.03, 1.1, 1])
    world.add_geom(name="mat", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, MAT_Z], material="mat",
                   friction=[1.0, 0.005, 0.0005])
    world.add_light(name="room", pos=[0.3, 0.5, 1.7], dir=[0.0, -0.3, -1.0], diffuse=[0.55, 0.55, 0.53], castshadow=True)
    world.add_light(name="fill", pos=[-0.5, 0.8, 1.3], dir=[0.6, -0.6, -1.0], diffuse=[0.2, 0.2, 0.2], castshadow=False)
    _add_wedges(spec, world)
    _add_surroundings(spec, world)
    _add_jar(spec, world)
    camera = CAL["camera"]
    world.add_camera(name="front", pos=camera["pos"], quat=camera["quat"], fovy=camera["fovy"])
    wrist = CAL.get("wrist_camera")
    if wrist:
        cam = spec.camera("wrist_cam")
        cam.pos, cam.quat, cam.fovy = wrist["pos"], wrist["quat"], wrist["fovy"]
    return spec
