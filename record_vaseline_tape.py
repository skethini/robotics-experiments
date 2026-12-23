"""Record teleoperated demos of the Vaseline-above-the-tape ramp task with lerobot-record.

Success: the Vaseline is released on the ramp, fully above (uphill of) the tape line. Hovering does not
count. It may roll back down afterwards.

This runs LeRobot's own recorder with two changes, both taken from teleop_practice.py:
- On connecting, the follower holds where it is (no lunge to an old goal, turn counts cleared).
- Before the first episode it asks for Enter, then glides onto the leader's pose.
Only that glide is speed-limited. After it, the follower tracks the leader at full speed.

Cameras go through so101_camera: the cropped front camera and the full wrist camera.
Each run adds --episodes episodes to the same dataset, so record in batches (10, then 15, then 25)
and train between them. Keys while recording: right arrow ends the episode or the reset early,
left arrow redoes it, Escape stops, and also saves the episode in progress.
To stop without keeping it, press left arrow and then Escape. Ctrl-C drops it too.

Run from Terminal.app with record_vaseline_tape.command.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lerobot.scripts.lerobot_record as lerobot_record

from so101_camera import FrontCropCameraConfig, WristCameraConfig  # noqa: F401  registers the camera types
from teleop_practice import FOLLOWER_PORT, LEADER_PORT, WARN_GAP_DEG, glide_to_leader, hold_in_place

REPO_ID = "local/so101-vaseline-tape"
ROOT = Path.home() / ".cache/huggingface/lerobot" / REPO_ID
TASK = "Place the Vaseline on the ramp above the tape"
FPS = 30


def episodes_so_far() -> int:
    info = ROOT / "meta/info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def set_aside_empty_dataset() -> None:
    """A run that stops before its first save leaves a folder LeRobot can neither resume nor overwrite."""
    if ROOT.exists() and episodes_so_far() == 0:
        aside = ROOT.with_name(f"{ROOT.name}_empty_{time.strftime('%Y%m%d_%H%M%S')}")
        ROOT.rename(aside)
        print(f"Moved an earlier run with no saved episodes to {aside}")


def confirm_start(robot, leader) -> None:
    """Ask for Enter, and once more if a joint is far from the leader. The glide is speed-limited either way."""
    input("Hold the leader still near the follower's pose and press Enter to start (Ctrl-C cancels). ")
    observation, action = robot.get_observation(), leader.get_action()
    gaps = {k.split(".")[0]: round(abs(action[k] - observation[k])) for k in action}
    print("Follower is this far from the leader (degrees):", gaps, flush=True)
    far = [joint for joint, gap in gaps.items() if gap > WARN_GAP_DEG]
    if far:
        input(f"{', '.join(far)} will make a bigger move. Move the leader closer if you like, check the arm's path "
              "is clear, then press Enter to glide. ")


def install_safe_start(glide_s: float, max_step: float) -> None:
    """Make the follower hold still on connect, then glide to the leader before the first episode."""
    arms = {}
    make_robot, make_teleop = lerobot_record.make_robot_from_config, lerobot_record.make_teleoperator_from_config

    def robot_from_config(config):
        robot = make_robot(config)
        configure = robot.configure
        robot.configure = lambda: (hold_in_place(robot), configure())
        connect = robot.connect

        def connect_then_check():
            connect()
            confirm_start(robot, arms["leader"])

        robot.connect = connect_then_check
        return robot

    def teleop_from_config(config):
        arms["leader"] = make_teleop(config)
        return arms["leader"]

    def start_episode(robot):
        if not arms.pop("glided", False) and "leader" in arms:
            print(f"Gliding onto the leader over {glide_s:.0f} s. Hold it still until you hear 'Recording episode'.", flush=True)
            glide_to_leader(robot, arms["leader"], glide_s, FPS, max_step)
        arms["glided"] = True

    lerobot_record.make_robot_from_config = robot_from_config
    lerobot_record.make_teleoperator_from_config = teleop_from_config
    lerobot_record.start_episode = start_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=10, help="Episodes to add in this run")
    parser.add_argument("--episode-time", type=float, default=20.0, help="Seconds per episode")
    parser.add_argument("--reset-time", type=float, default=15.0, help="Seconds to move the Vaseline between episodes")
    parser.add_argument("--max-step", type=float, default=2.0, help="Largest joint move per command during the first glide, in degrees")
    parser.add_argument("--glide", type=float, default=4.0, help="Seconds to ease onto the leader's pose")
    args = parser.parse_args()

    set_aside_empty_dataset()
    done = episodes_so_far()
    print(f"Dataset {REPO_ID}: {done} episodes so far, adding {args.episodes} (total {done + args.episodes}).")
    print(f"Task prompt: {TASK!r}")
    print("Success = released on the ramp, fully above the tape. Same ready pose every time.")
    print("Keys: right arrow ends an episode or a reset early, left arrow redoes it, Escape saves it and stops."
          "\nKeep this terminal focused: the keys are read from it.\n", flush=True)

    install_safe_start(args.glide, args.max_step)
    sys.argv = [
        "lerobot-record",
        "--robot.type=so101_follower",
        f"--robot.port={FOLLOWER_PORT}",
        "--robot.id=my_follower_arm",
        f"--robot.cameras={{front: {{type: opencv_front_crop, fps: {FPS}}}, wrist: {{type: opencv_wrist, fps: {FPS}}}}}",
        "--teleop.type=so101_leader",
        f"--teleop.port={LEADER_PORT}",
        "--teleop.id=my_awesome_leader_arm",
        f"--dataset.repo_id={REPO_ID}",
        f"--dataset.root={ROOT}",
        f"--dataset.single_task={TASK}",
        f"--dataset.fps={FPS}",
        f"--dataset.num_episodes={args.episodes}",
        f"--dataset.episode_time_s={args.episode_time}",
        f"--dataset.reset_time_s={args.reset_time}",
        "--dataset.push_to_hub=false",
        # Encode while recording: saving takes under a second instead of about 15.
        "--dataset.streaming_encoding=true",
        f"--resume={'true' if done else 'false'}",
    ]
    lerobot_record.main()
    print(f"\n{episodes_so_far()} episodes saved in {ROOT}")


if __name__ == "__main__":
    main()
