"""Fit the sim front camera to the training videos.

Two steps, each using what pins it down best:

1. Field of view and tilt from the mat. The mat is a large rectangle on the table, so its two
   vanishing points give the focal length and the table plane's orientation in the camera.
2. Yaw about the table normal and position from point pairs in the workspace:
   - grasp pairs (automatic, from ``extract calib``): the jar's pixel in an episode's first frame,
     and the jaw midpoint from forward kinematics at the moment the gripper closed on it;
   - optional hand-labelled pixels of the fixed jaw's tip in a few frames.

Every workspace point is near the table, so these points cannot separate focal length from
distance (the reprojection error moves by about 1 px between 30 and 75 degrees). That is why the
field of view comes from the mat.

The silhouette IoU between the sim arm and the real arm (where a frame differs from the empty-table
plate) is reported as a check, with overlays, but is not optimised: on these frames it rewards
cameras that put the jar further from where the demos grasped it.

    python -m so101_sim.calibrate_camera --calib-dir calib --plate so101_sim/assets/plate_raw.png \\
        --mat-corners so101_sim/assets/mat_corners.json --overlay-dir calib/overlay
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

from so101_sim.joints import JointMap
from so101_sim.scene import (
    ASSETS,
    CAMERA_PATH,
    HEIGHT,
    WIDTH,
    CameraParams,
    SceneConfig,
    build_model,
    project,
    robot_geom_ids,
    unproject_to_plane,
)

# Plain int: comparing a NumPy array to the enum object runs elementwise in Python (~0.3 s/frame).
GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)
MAT_CORNERS_PATH = ASSETS / "mat_corners.json"
# Book and jar move between episodes, so they are left out of the silhouette check.
IGNORE_POLYGON = [[690, 140], [1120, 280], [1010, 500], [670, 350]]


# ------------------------------------------------------------------ table plane from the mat
def _vanishing_point(a, b, c, d) -> np.ndarray:
    """Homogeneous intersection of line ab and line cd."""
    v = np.cross(np.cross([*a, 1.0], [*b, 1.0]), np.cross([*c, 1.0], [*d, 1.0]))
    return v / v[2]


def fovy_from_rectangle(corners_px) -> float:
    """Vertical field of view, degrees, from one image of a rectangle (corners in order around it).

    The vanishing points v1, v2 of a rectangle's two side directions satisfy
    (v1 - c).(v2 - c) = -f^2 for a pinhole camera with principal point c at the image centre.
    """
    a, b, c, d = (np.asarray(p, float) for p in corners_px)
    centre = np.array([WIDTH / 2, HEIGHT / 2])
    v1, v2 = _vanishing_point(a, b, d, c)[:2], _vanishing_point(a, d, b, c)[:2]
    f2 = -float(np.dot(v1 - centre, v2 - centre))
    if f2 <= 0:
        raise ValueError("These corners do not give a real focal length")
    return float(np.degrees(2 * np.arctan((HEIGHT / 2) / np.sqrt(f2))))


def table_frame_in_camera(corners_px, fovy: float) -> np.ndarray:
    """3x3 matrix whose columns are a table-aligned x, y and the up normal, in OpenCV camera axes."""
    a, b, c, d = (np.asarray(p, float) for p in corners_px)
    focal = (HEIGHT / 2) / np.tan(np.deg2rad(fovy) / 2)
    k_inv = np.linalg.inv(np.array([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1.0]]))
    d1 = k_inv @ _vanishing_point(a, b, d, c)
    d2 = k_inv @ _vanishing_point(a, d, b, c)
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    up = np.cross(d1, d2)
    up /= np.linalg.norm(up)
    if up[1] > 0:  # OpenCV y points down the image; the table normal points up
        up = -up
    x = d1 - (d1 @ up) * up
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(up, x), up], axis=1)


def camera_from_plane(table_in_cam: np.ndarray, fovy: float, yaw: float, pos) -> CameraParams:
    """Camera whose tilt comes from the table plane, with ``yaw`` about world z and position ``pos``."""
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    world_in_cam = table_in_cam @ rz.T
    cam_in_world = world_in_cam.T  # columns: OpenCV camera x, y, z in world axes
    # MuJoCo camera: x right, y up, looks along -z.
    mj = np.stack([cam_in_world[:, 0], -cam_in_world[:, 1], -cam_in_world[:, 2]], axis=1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mj.flatten())
    return CameraParams(pos=[float(v) for v in pos], quat=quat.tolist(), fovy=float(fovy))


def solve_yaw_and_position(table_in_cam, fovy, world: np.ndarray, pixels: np.ndarray) -> tuple[CameraParams, float]:
    """Least squares over yaw and position, robust to a few bad pairs. Returns the camera and mean px error."""
    def residual(x):
        return (project(camera_from_plane(table_in_cam, fovy, x[0], x[1:]), world) - pixels).ravel()

    best = None
    for yaw in np.linspace(-np.pi, np.pi, 24, endpoint=False):
        cam = camera_from_plane(table_in_cam, fovy, yaw, [0.0, 0.0, 0.0])
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.asarray(cam.quat))
        start = world.mean(axis=0) + 0.5 * rot.reshape(3, 3)[:, 2]  # half a metre behind the image plane
        if start[2] <= 0.05:
            continue
        result = least_squares(residual, [yaw, *start], loss="huber", f_scale=15.0)
        if best is None or result.cost < best.cost:
            best = result
    camera = camera_from_plane(table_in_cam, fovy, best.x[0], best.x[1:])
    error = float(np.linalg.norm(project(camera, world) - pixels, axis=1).mean())
    return camera, error


# -------------------------------------------------------------------------------- point pairs
def jaw_tip(data: mujoco.MjData) -> np.ndarray:
    """Tip of the fixed (long) jaw. It does not move with the gripper."""
    return data.geom("fixed_jaw_sph_tip1").xpos.copy()


def jaw_midpoint(data: mujoco.MjData) -> np.ndarray:
    return (data.geom("fixed_jaw_sph_tip1").xpos + data.geom("moving_jaw_sph_tip1").xpos) / 2


def grasp_points(pairs: list[dict], joint_map: JointMap, jar_height: float) -> tuple[np.ndarray, np.ndarray]:
    """World and pixel points from grasp pairs. Grasps whose jaws were not at the table are dropped."""
    model = build_model()
    data = mujoco.MjData(model)
    world, pixels = [], []
    for pair in pairs:
        data.qpos[:6] = joint_map.to_sim(pair["grasp_state"])
        mujoco.mj_kinematics(model, data)
        mid = jaw_midpoint(data)
        if mid[2] > jar_height:
            continue
        # The lid's visible centre sits about two thirds of the way up the jar.
        world.append([mid[0], mid[1], jar_height * 0.66])
        pixels.append(pair["jar_pixel"])
    return np.array(world), np.array(pixels, float)


def tip_points(frames: list[dict], keypoints: dict[int, list[float]], joint_map: JointMap):
    model = build_model()
    data = mujoco.MjData(model)
    world, pixels = [], []
    for index, uv in keypoints.items():
        data.qpos[:6] = joint_map.to_sim(frames[index]["state"])
        mujoco.mj_kinematics(model, data)
        world.append(jaw_tip(data))
        pixels.append(uv)
    return np.array(world), np.array(pixels, float)


# ---------------------------------------------------------------------------------- checks
def difference_mask(frame: np.ndarray, plate: np.ndarray, threshold: int = 45) -> np.ndarray:
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (5, 5), 0), cv2.GaussianBlur(plate, (5, 5), 0)).max(axis=2)
    mask = (diff > threshold).astype(np.uint8)
    # Camera jitter between episodes leaves thin lines along table edges. Remove them.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return mask.astype(bool)


def arm_mask(camera: CameraParams, state, joint_map: JointMap, include_base: bool = True) -> np.ndarray:
    model = build_model(SceneConfig(camera=camera))
    data = mujoco.MjData(model)
    data.qpos[:6] = joint_map.to_sim(state)
    data.qpos[6:9] = [5.0, 5.0, 0.0]  # jar out of view
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, "front")
        seg = renderer.render()
    lut = np.zeros(model.ngeom + 1, bool)  # the last slot catches id -1
    lut[robot_geom_ids(model, include_base=include_base)] = True
    return (seg[:, :, 1] == GEOM_TYPE) & lut[seg[:, :, 0]]


def silhouette_iou(camera: CameraParams, frames: list[dict], plate: np.ndarray, joint_map: JointMap) -> float:
    valid = np.full((HEIGHT, WIDTH), 255, np.uint8)
    cv2.fillPoly(valid, [np.array(IGNORE_POLYGON, np.int32)], 0)
    valid = valid > 0
    scores = []
    for item in frames:
        target = difference_mask(cv2.imread(str(item["image"])), plate) & valid
        rendered = arm_mask(camera, item["state"], joint_map, include_base=False) & valid
        union = np.count_nonzero(rendered | target)
        scores.append(np.count_nonzero(rendered & target) / union if union else 0.0)
    return float(np.mean(scores))


def overlay(camera: CameraParams, item: dict, joint_map: JointMap) -> np.ndarray:
    """The real frame with the sim arm tinted magenta over it."""
    arm = arm_mask(camera, item["state"], joint_map)
    frame = cv2.imread(str(item["image"]))
    out = frame.copy()
    out[arm] = (0.55 * frame[arm] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
    out[cv2.Canny(arm.astype(np.uint8) * 255, 50, 150) > 0] = (0, 255, 0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-dir", type=Path, required=True,
                        help="Output of `extract calib`: grasp_pairs.json, frames.json and frame images")
    parser.add_argument("--plate", type=Path, required=True, help="Empty-table plate, before the book is removed")
    parser.add_argument("--mat-corners", type=Path, default=MAT_CORNERS_PATH,
                        help="JSON [[u, v] x 4]: the mat's corners in the plate, in order around the mat")
    parser.add_argument("--keypoints", type=Path, default=None,
                        help="Optional JSON {frame index: [u, v]}: the fixed jaw's tip in frames.json frames")
    parser.add_argument("--jar-height", type=float, default=0.026)
    parser.add_argument("--out", type=Path, default=CAMERA_PATH)
    parser.add_argument("--overlay-dir", type=Path, default=None)
    args = parser.parse_args()

    frames = json.loads((args.calib_dir / "frames.json").read_text())
    for item in frames:
        item["image"] = args.calib_dir / Path(item["image"]).name
    pairs = json.loads((args.calib_dir / "grasp_pairs.json").read_text())
    mat = json.loads(args.mat_corners.read_text())
    joint_map = JointMap()

    fovy = fovy_from_rectangle(mat)
    table_in_cam = table_frame_in_camera(mat, fovy)
    print(f"1. mat: vertical field of view {fovy:.1f} degrees", flush=True)

    world, pixels = grasp_points(pairs, joint_map, args.jar_height)
    print(f"   {len(world)} of {len(pairs)} grasp pairs have the jaws at the table", flush=True)
    if args.keypoints is not None:
        keypoints = {int(k): v for k, v in json.loads(args.keypoints.read_text()).items()}
        tips_world, tips_px = tip_points(frames, keypoints, joint_map)
        world, pixels = np.vstack([world, tips_world]), np.vstack([pixels, tips_px])
        print(f"   plus {len(tips_world)} labelled jaw tips", flush=True)
    camera, error = solve_yaw_and_position(table_in_cam, fovy, world, pixels)
    print(f"2. workspace points: {error:.1f} px mean error", flush=True)

    grasp_world, grasp_px = grasp_points(pairs, joint_map, args.jar_height)
    back = unproject_to_plane(camera, grasp_px, args.jar_height * 0.66)[:, :2]
    gap = np.linalg.norm(back - grasp_world[:, :2], axis=1)
    mat_world = unproject_to_plane(camera, np.array(mat, float), 0.0)[:, :2]
    mat_size = [float(np.linalg.norm(mat_world[(i + 1) % 4] - mat_world[i])) for i in (0, 1)]
    plate = cv2.imread(str(args.plate))
    iou = silhouette_iou(camera, frames, plate, joint_map)
    print(f"   jar (from the image) to grasp (from the arm): median {100 * np.median(gap):.1f} cm, "
          f"mean {100 * gap.mean():.1f} cm")
    print(f"   mat comes out {mat_size[0] * 100:.1f} x {mat_size[1] * 100:.1f} cm (measure yours to check the scale)")
    print(f"   arm silhouette IoU {iou:.3f} over {len(frames)} frames")
    camera.save(args.out, workspace_px_error=round(error, 1), jar_to_grasp_median_m=round(float(np.median(gap)), 4),
                mat_size_m=[round(v, 4) for v in mat_size], silhouette_iou=round(iou, 3))
    print(f"wrote {args.out}")

    if args.overlay_dir is not None:
        args.overlay_dir.mkdir(parents=True, exist_ok=True)
        for item in frames:
            cv2.imwrite(str(args.overlay_dir / Path(item["image"]).name), overlay(camera, item, joint_map))


if __name__ == "__main__":
    main()
