"""Replay one recorded demo's actions on the real SO-101, open loop, with no model.

This answers one question: does the current setup still match the demos? If the arm,
fed the exact joint targets from a demo that worked, does not reach the Vaseline placed
where it was in that demo, no policy trained on those demos can do better.

Run it twice from Terminal.app (camera and serial port access):

    python replay_demo.py --episode 30                                       # raw demo actions
    python replay_demo.py --episode 30 --joint-offsets pi0_joint_offsets.json  # with the offsets

Before each run a window blends the live camera with the demo's first frame. Move the
Vaseline and book until they overlap their ghosts, then press Space to start (q quits).
If the camera moved since the demos, pass --camera-warp outputs/camera_warp.json so the
overlay compares like with like; the warp only changes the preview, never the motion.

Without --robot-free it moves the arm: stay next to it, Ctrl-C stops it.
Each run saves video.mp4 and steps.jsonl under outputs/replays/.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from so101_ports import FOLLOWER_PORT

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
DATASET = "sumedhakethini/so101-vaseline-pi0"
FPS = 30


def load_episode(episode: int):
    """The demo's actions, states and first camera frame (BGR)."""
    from so101_sim import extract

    root, episodes, frames = extract.load_dataset(DATASET, videos=True)
    rows = frames[frames.episode_index == episode].sort_values("frame_index")
    if rows.empty:
        raise SystemExit(f"Episode {episode} is not in {DATASET}.")
    actions = np.stack(rows["action"].to_numpy()).astype(float)
    states = np.stack(rows["observation.state"].to_numpy()).astype(float)
    first_frame = extract.read_frame(root, episodes, episode, 0)
    return actions, states, first_frame


def load_offsets(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros(len(JOINTS))
    table = json.loads(path.read_text())["offset_deg"]
    return np.array([float(table.get(name, 0.0)) for name in JOINTS])


def frame_bgr(observation) -> np.ndarray:
    frame = observation["front"]
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    return cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)


def read_state(observation) -> np.ndarray:
    return np.array([float(observation[name]) for name in JOINTS])


def send(robot, target: np.ndarray) -> None:
    robot.send_action({name: float(value) for name, value in zip(JOINTS, target, strict=True)})


def align_scene(robot, demo_frame: np.ndarray, warp) -> bool:
    """Blend live and demo views until the user presses Space (True) or q (False)."""
    print("Line the Vaseline and book up with their ghosts, then press Space in the window (q quits).",
          flush=True)
    while True:
        live = frame_bgr(robot.get_observation())
        if warp is not None:
            live = warp(live)
        if live.shape != demo_frame.shape:
            live = cv2.resize(live, demo_frame.shape[1::-1])
        view = cv2.addWeighted(live, 0.5, demo_frame, 0.5, 0)
        cv2.putText(view, "live + demo start   Space: start   q: quit", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imshow("replay_demo", cv2.resize(view, (960, 540)))
        key = cv2.waitKey(30) & 0xFF
        if key == ord(" "):
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            return True
        if key == ord("q"):
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            return False


def move_to(robot, target: np.ndarray, seconds: float = 3.0) -> None:
    """Glide from the current pose to ``target`` so the replay does not start with a jump."""
    start = read_state(robot.get_observation())
    steps = max(1, int(seconds * FPS))
    for i in range(1, steps + 1):
        send(robot, start + (target - start) * i / steps)
        time.sleep(1.0 / FPS)
    time.sleep(0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", type=int, default=30,
                        help="Demo to replay. 8-47 use the main camera; 30 grasped and released cleanly.")
    parser.add_argument("--joint-offsets", type=Path,
                        help="pi0_joint_offsets.json: subtracted from the demo actions, as the Pi0 client does")
    parser.add_argument("--camera-warp", type=Path, help="Only for the alignment preview")
    parser.add_argument("--speed", type=float, default=1.0, help="0.5 replays at half speed")
    parser.add_argument("--out", type=Path, default=Path("outputs/replays"))
    parser.add_argument("--robot-free", action="store_true",
                        help="Load the demo and save its first frame without touching the arm")
    args = parser.parse_args()

    actions, states, demo_frame = load_episode(args.episode)
    offsets = load_offsets(args.joint_offsets)
    targets = actions - offsets  # demo reading = current reading + offset
    label = "offsets" if args.joint_offsets else "raw"
    run_dir = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_ep{args.episode}_{label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(run_dir / "demo_first_frame.jpg"), demo_frame)
    print(f"Episode {args.episode}: {len(targets)} steps, {len(targets) / FPS:.1f} s. "
          f"Offsets: {dict(zip((j.split('.')[0] for j in JOINTS), (round(float(v), 1) for v in offsets)))}", flush=True)
    print(f"Saving to {run_dir}", flush=True)
    if args.robot_free:
        print("Start pose (sent to the arm):", {j.split(".")[0]: round(float(v), 1) for j, v in zip(JOINTS, targets[0])})
        return

    from lerobot.cameras.configs import Cv2Rotation
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    warp = None
    if args.camera_warp:
        from so101_sim.camera_warp import CameraWarp

        warp = CameraWarp(args.camera_warp)

    robot = SO101Follower(
        SO101FollowerConfig(
            port=FOLLOWER_PORT,
            id="my_follower_arm",
            max_relative_target=15.0,
            cameras={"front": OpenCVCameraConfig(index_or_path=0, fps=30, width=1280, height=720,
                                                 rotation=Cv2Rotation.ROTATE_180)},
        )
    )
    print("Connecting to the follower. Power must be on.", flush=True)
    robot.connect()
    video = None
    log = open(run_dir / "steps.jsonl", "w")
    try:
        if not align_scene(robot, demo_frame, warp):
            return
        print("Moving to the demo's start pose...", flush=True)
        move_to(robot, targets[0])
        video = cv2.VideoWriter(str(run_dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 720))
        print("Replaying. Ctrl-C stops the arm.", flush=True)
        period = 1.0 / (FPS * args.speed)
        start = time.perf_counter()
        errors = []
        for i, target in enumerate(targets):
            observation = robot.get_observation()
            state = read_state(observation)
            video.write(frame_bgr(observation))
            send(robot, target)
            # How far the arm is from where the demo arm was at this step, in demo-calibration degrees.
            errors.append(state + offsets - states[i])
            log.write(json.dumps({"step": i, "target": target.round(2).tolist(), "state": state.round(2).tolist(),
                                  "demo_state": states[i].round(2).tolist()}) + "\n")
            time.sleep(max(0.0, start + (i + 1) * period - time.perf_counter()))
        time.sleep(1.0)
        errors = np.abs(np.array(errors))
        print("\nMean / max distance from the demo arm's pose, per joint (degrees):")
        for name, mean, worst in zip(JOINTS, errors.mean(0), errors.max(0)):
            print(f"  {name.split('.')[0]:14s} {mean:6.1f} / {worst:6.1f}")
        print("\nNow the question that matters: did the gripper close on the Vaseline and put it on the book?")
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        log.close()
        if video is not None:
            video.release()
        robot.disconnect()
        print(f"Saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
