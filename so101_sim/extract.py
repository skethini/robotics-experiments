"""Build the sim's real-world assets from the LeRobot training dataset.

    python -m so101_sim.extract plate            # empty-table background (median of the episode videos)
    python -m so101_sim.extract calib calib/     # frames and grasp pairs for calibrate_camera
    python -m so101_sim.extract task             # jar start positions, book pose, arm start states
    python -m so101_sim.extract plate            # again, now that the book's pose is known: paint it out

Episodes 0-2 were filmed from another corner of the table, and episodes 3-7 from
slightly closer. Everything here uses episodes 8-47, which share one camera
position to within about 20 px.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from so101_sim.env import PLATE_PATH, TASK_PATH
from so101_sim.joints import JointMap
from so101_sim.scene import ASSETS, HEIGHT, WIDTH, CameraParams, build_model, project, unproject_to_plane

DATASET = "sumedhakethini/so101-vaseline-pi0"
VIDEO_KEY = "observation.images.front"
MAIN_CAMERA_EPISODES = range(8, 48)
RAW_PLATE_PATH = ASSETS / "plate_raw.png"
FPS = 30

# Book cover corners in the last frames of episode 40 (1280x720), where the arm is parked:
# far, right and near corners of the top cover. The fourth is under the arm and is completed
# as a parallelogram on the table.
BOOK_CORNERS_EP40 = [[850, 167], [1100, 301], [959, 447]]
# "Radically Happy: A User's Guide to the Mind", hardcover (6.2 x 8.3 x 0.87 in); its thickness
# matches what the frames show. The 2019 paperback would be 0.203 x 0.153 x 0.016.
BOOK_SIZE_M = (0.211, 0.157, 0.022)
JAR_HEIGHT_M = 0.026


# ----------------------------------------------------------------------------- dataset
def load_dataset(repo: str, videos: bool) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    patterns = ["meta/**", "data/**"]
    if videos:
        patterns.append(f"videos/{VIDEO_KEY}/**")
    root = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns))
    episodes = pd.concat(pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet")))
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    return root, episodes.set_index("episode_index"), frames


def video_path(root: Path, row: pd.Series) -> Path:
    chunk = int(row[f"videos/{VIDEO_KEY}/chunk_index"])
    file = int(row[f"videos/{VIDEO_KEY}/file_index"])
    return root / "videos" / VIDEO_KEY / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"


def read_frame(root: Path, episodes: pd.DataFrame, episode: int, frame_index: int) -> np.ndarray:
    """One exact BGR frame, decoded by ffmpeg (OpenCV cannot always decode AV1)."""
    row = episodes.loc[episode]
    seconds = float(row[f"videos/{VIDEO_KEY}/from_timestamp"]) + frame_index / FPS + 0.001
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(video_path(root, row)), "-ss", f"{seconds:.4f}",
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(out, np.uint8).reshape(HEIGHT, WIDTH, 3).copy()


def episode_states(frames: pd.DataFrame, episode: int) -> np.ndarray:
    rows = frames[frames.episode_index == episode].sort_values("frame_index")
    return np.stack(rows["observation.state"].to_numpy())


def sample_frames(root: Path, episodes: pd.DataFrame, episode: int, every_s: float) -> list[np.ndarray]:
    row = episodes.loc[episode]
    start = float(row[f"videos/{VIDEO_KEY}/from_timestamp"])
    end = float(row[f"videos/{VIDEO_KEY}/to_timestamp"])
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-ss", f"{start:.4f}", "-to", f"{end - 0.05:.4f}", "-i",
             str(video_path(root, row)), "-vf", f"fps={1 / every_s}", f"{tmp}/%04d.png"],
            check=True,
        )
        return [cv2.imread(str(p)) for p in sorted(Path(tmp).glob("*.png"))]


# ------------------------------------------------------------------------------ images
def median_plate(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median: the arm and jar move, so the table, mat and arm base remain."""
    stack = np.stack(frames)
    out = np.empty(stack.shape[1:], np.uint8)
    for y in range(0, stack.shape[1], 90):  # in bands, to keep memory down
        out[y:y + 90] = np.median(stack[:, y:y + 90], axis=0)
    return out


def book_footprint_px(camera: CameraParams, book_pose, book_size, margin_m: float = 0.015) -> np.ndarray:
    x, y, yaw = book_pose
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    hx, hy = book_size[0] / 2 + margin_m, book_size[1] / 2 + margin_m
    corners = [np.append(rot @ [sx * hx, sy * hy] + [x, y], z)
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)) for z in (0.0, book_size[2])]
    return cv2.convexHull(project(camera, np.array(corners)).astype(np.int32))


def remove_book(plate: np.ndarray, camera: CameraParams, book_pose, book_size) -> np.ndarray:
    """Paint the averaged book out of the plate. The sim draws its own book there."""
    mask = np.zeros(plate.shape[:2], np.uint8)
    cv2.fillPoly(mask, [book_footprint_px(camera, book_pose, book_size)], 255)
    return cv2.inpaint(plate, mask, 15, cv2.INPAINT_TELEA)


def find_jar(frame: np.ndarray) -> np.ndarray | None:
    """Pixel centre of the jar's pink lid in a BGR frame, or None."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, (160, 70, 110), (180, 255, 255)) | cv2.inRange(hsv, (0, 70, 110), (5, 255, 255))
    pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(pink)
    if count <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < 150:
        return None
    return centroids[best]


def grasp_frame(gripper: np.ndarray) -> int | None:
    """First frame where the gripper, after opening, has closed by 5 or more and stopped closing."""
    peak = int(np.argmax(gripper[: int(len(gripper) * 0.7)]))
    for i in range(peak + 1, len(gripper) - 6):
        if gripper[peak] - gripper[i] >= 5 and gripper[i + 5] >= gripper[i] - 0.3:
            return i
    return None


# ------------------------------------------------------------------------------ geometry
def book_pose_from_corners(camera: CameraParams, corners_px) -> tuple[list[float], list[float]]:
    """Centre (x, y) and yaw of the book from three visible top-cover corners (far, right, near).

    The size is the book's published size (BOOK_SIZE_M), not the one measured in the image: on
    the table plane a few pixels of corner error is a centimetre or more.
    """
    far, right, near = unproject_to_plane(camera, np.array(corners_px, float), BOOK_SIZE_M[2])[:, :2]
    long_edge = right - far
    short_edge = near - right
    yaw = float(np.arctan2(long_edge[1], long_edge[0]))
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    half_l, half_s = BOOK_SIZE_M[0] / 2, BOOK_SIZE_M[1] / 2
    # The three corners in the book's own frame, then the centre that best places them.
    local = np.array([[-half_l, -half_s], [half_l, -half_s], [half_l, half_s]])
    if np.cross(np.append(long_edge, 0), np.append(short_edge, 0))[2] < 0:
        local[:, 1] *= -1
    centre = np.mean(np.array([far, right, near]) - local @ rot.T, axis=0)
    return [float(centre[0]), float(centre[1]), yaw], [float(v) for v in BOOK_SIZE_M]


# ---------------------------------------------------------------------------------- CLI
def cmd_plate(args) -> None:
    root, episodes, _ = load_dataset(args.dataset, videos=True)
    frames = []
    for episode in MAIN_CAMERA_EPISODES:
        frames += sample_frames(root, episodes, episode, args.every)
    print(f"median of {len(frames)} frames", flush=True)
    raw = median_plate(frames)
    cv2.imwrite(str(RAW_PLATE_PATH), raw)
    print(f"wrote {RAW_PLATE_PATH}")
    if TASK_PATH.is_file() and (ASSETS / "camera.json").is_file():
        task = json.loads(TASK_PATH.read_text())
        cv2.imwrite(str(PLATE_PATH), remove_book(raw, CameraParams.load(), task["book_pose"], task["book_size"]))
        print(f"wrote {PLATE_PATH}")
    else:
        print("Next: `extract calib`, calibrate_camera, `extract task`, then `extract plate` again to remove the book.")


def cmd_calib(args) -> None:
    root, episodes, frames = load_dataset(args.dataset, videos=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    listed = []
    for episode in range(MAIN_CAMERA_EPISODES.start, MAIN_CAMERA_EPISODES.stop, 4):
        states = episode_states(frames, episode)
        for fraction in (0.3, 0.5, 0.7):
            index = int(len(states) * fraction)
            name = f"e{episode:02d}_f{index:04d}.png"
            cv2.imwrite(str(out / name), read_frame(root, episodes, episode, index))
            listed.append({"image": name, "episode": episode, "frame": index,
                           "state": [round(float(v), 4) for v in states[index]]})
    (out / "frames.json").write_text(json.dumps(listed, indent=1) + "\n")
    pairs = []
    for episode in MAIN_CAMERA_EPISODES:
        states = episode_states(frames, episode)
        jar = find_jar(read_frame(root, episodes, episode, 0))
        grasp = grasp_frame(states[:, 5])
        if jar is None or grasp is None:
            print(f"episode {episode}: no {'jar' if jar is None else 'grasp'} found, skipped")
            continue
        pairs.append({"episode": episode, "jar_pixel": [round(float(v), 1) for v in jar],
                      "grasp_frame": grasp, "grasp_state": [round(float(v), 4) for v in states[grasp]]})
    (out / "grasp_pairs.json").write_text(json.dumps(pairs, indent=1) + "\n")
    print(f"wrote {len(listed)} frames and {len(pairs)} grasp pairs to {out}")


def cmd_task(args) -> None:
    camera = CameraParams.load()
    pairs = json.loads((args.calib_dir / "grasp_pairs.json").read_text())
    _, _, frames = load_dataset(args.dataset, videos=False)
    book_pose, book_size = book_pose_from_corners(camera, BOOK_CORNERS_EP40)
    jar_xy, start_states, used = [], [], []
    for pair in pairs:
        point = unproject_to_plane(camera, np.array(pair["jar_pixel"]), JAR_HEIGHT_M * 0.66)[0]
        jar_xy.append([round(float(point[0]), 4), round(float(point[1]), 4)])
        start_states.append([round(float(v), 3) for v in episode_states(frames, pair["episode"])[0]])
        used.append(pair["episode"])

    # Where the arm closed on the jar (forward kinematics). Replays put the jar there, which tests
    # the physics apart from the camera. Comparing it with the image estimate checks the camera.
    model = build_model()
    data = mujoco.MjData(model)
    joint_map = JointMap()
    gaps, grasp_xy = [], []
    for pair, xy in zip(pairs, jar_xy):
        data.qpos[:6] = joint_map.to_sim(pair["grasp_state"])
        mujoco.mj_kinematics(model, data)
        mid = (data.geom("fixed_jaw_sph_tip1").xpos + data.geom("moving_jaw_sph_tip1").xpos) / 2
        at_table = mid[2] < JAR_HEIGHT_M
        grasp_xy.append([round(float(mid[0]), 4), round(float(mid[1]), 4)] if at_table else None)
        if at_table:
            gaps.append(float(np.linalg.norm(mid[:2] - xy)))

    data_out = {
        "source": f"{args.dataset}, episodes {MAIN_CAMERA_EPISODES.start}-{MAIN_CAMERA_EPISODES.stop - 1}",
        "book_pose": [round(v, 4) for v in book_pose],
        "book_size": [round(v, 4) for v in book_size],
        "jar_xy": jar_xy,
        "start_states": start_states,
        "episodes": used,
        "grasp_xy": grasp_xy,
        "jar_to_grasp_median_m": round(float(np.median(gaps)), 4) if gaps else None,
    }
    TASK_PATH.write_text(json.dumps(data_out, indent=1) + "\n")
    print(f"book centre {data_out['book_pose'][:2]} m, yaw {np.degrees(book_pose[2]):.0f} deg, "
          f"size {book_size[0] * 100:.1f} x {book_size[1] * 100:.1f} cm")
    print(f"{len(jar_xy)} jar start positions; jar-to-grasp median {100 * np.median(gaps):.1f} cm; wrote {TASK_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=DATASET)
    sub = parser.add_subparsers(dest="command", required=True)
    plate = sub.add_parser("plate")
    plate.add_argument("--every", type=float, default=2.0, help="Seconds between sampled frames")
    plate.set_defaults(run=cmd_plate)
    calib = sub.add_parser("calib")
    calib.add_argument("out", type=Path)
    calib.set_defaults(run=cmd_calib)
    task = sub.add_parser("task")
    task.add_argument("--calib-dir", type=Path, default=Path("calib"))
    task.set_defaults(run=cmd_task)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
