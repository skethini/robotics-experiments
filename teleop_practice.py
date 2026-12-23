"""Teleoperate the SO-101 with the leader arm and watch both cameras, to practice the AirPods task.

Run from Terminal.app (camera and serial port access) with teleop_practice.command.
The window shows what a policy would see: the cropped front camera and the wrist camera.
Nothing is recorded. Press q in the window or Ctrl-C to stop.

The follower never jumps: on connecting it holds where it is, then glides to the leader's pose
over a few seconds once you press Enter. Move the leader close to the follower's pose first.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

from motor_turns import clear_turn_counts
from so101_camera import FrontCropCameraConfig, WristCameraConfig

FOLLOWER_PORT = "/dev/tty.usbmodemFOLLOWER"
LEADER_PORT = "/dev/tty.usbmodemLEADER"
HEIGHT = 540
WARN_GAP_DEG = 25.0


def hold_in_place(robot) -> None:
    """Make the follower's goal its present position before torque switches on.

    A motor's old goal can be left in memory from the last session; switching torque on with
    it makes the arm lunge there. This runs just before LeRobot's own configure() re-enables torque.
    """
    robot.bus.disable_torque()
    clear_turn_counts(robot.bus)
    present = robot.bus.sync_read("Present_Position", num_retry=3)
    robot.bus.sync_write("Goal_Position", present)


def glide_to_leader(robot, leader, seconds: float, fps: int, max_step: float = 2.0) -> None:
    """Ease the follower onto the leader's pose, following the leader if it moves.

    Commands change by at most max_step per tick, and this returns only once they have caught up
    with the leader. Normal teleoperation can then follow it at full speed without a jump.
    Do not use LeRobot's max_relative_target for this: it caps the goal relative to the measured
    position, which is too little to lift the shoulder, so the arm stalls and falls behind.
    """
    start = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
    command = dict(start)
    steps = max(1, round(seconds * fps))
    i = 0
    while True:
        i += 1
        t = min(1.0, i / steps)
        ease = t * t * (3 - 2 * t)  # smoothstep: slow start, slow finish
        goal = leader.get_action()
        for k in command:
            step = start[k] + (goal[k] - start[k]) * ease - command[k]
            command[k] += max(-max_step, min(max_step, step))
        robot.send_action(command)
        time.sleep(1.0 / fps)
        if i >= steps and all(abs(goal[k] - command[k]) < 1e-6 for k in command):
            return


def tile(image, label: str) -> np.ndarray:
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (round(bgr.shape[1] * HEIGHT / bgr.shape[0]), HEIGHT))
    cv2.putText(bgr, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(bgr, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return bgr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-step", type=float, default=2.0,
                        help="Largest joint move per command during the first glide, in degrees; no cap after it")
    parser.add_argument("--glide", type=float, default=4.0, help="Seconds to ease onto the leader's pose")
    args = parser.parse_args()

    robot = SO101Follower(SO101FollowerConfig(
        port=FOLLOWER_PORT, id="my_follower_arm",
        cameras={"front": FrontCropCameraConfig(fps=30), "wrist": WristCameraConfig(fps=30)}))
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id="my_awesome_leader_arm"))
    print("Connecting. The follower will hold still.", flush=True)
    configure = robot.configure
    robot.configure = lambda: (hold_in_place(robot), configure())
    robot.connect()
    leader.connect()
    try:
        observation, action = robot.get_observation(), leader.get_action()
        gaps = {k.split(".")[0]: abs(action[k] - observation[k]) for k in action}
        print("Follower is this far from the leader (degrees):",
              {k: round(v) for k, v in gaps.items()}, flush=True)
        if max(gaps.values()) > WARN_GAP_DEG:
            print(f"Some joints are over {WARN_GAP_DEG:.0f} degrees apart. Move the leader nearer the follower's "
                  "pose first, or the glide will be a big move.", flush=True)
        input(f"Hold the leader and press Enter. The follower glides to it over {args.glide:.0f} s (Ctrl-C cancels).")
        glide_to_leader(robot, leader, args.glide, args.fps, args.max_step)
    except (KeyboardInterrupt, ConnectionError) as exc:
        if isinstance(exc, ConnectionError):
            print(f"\nStopped, the arm could not be read: {exc}\nCheck the cables at the motor named, "
                  "especially the wrist roll motor (5).", flush=True)
        leader.disconnect()
        robot.disconnect()  # torque off
        return
    print("Teleoperating. q in the window or Ctrl-C stops.", flush=True)
    period, frames, window = 1.0 / args.fps, 0, time.perf_counter()
    try:
        while True:
            started = time.perf_counter()
            observation = robot.get_observation()
            robot.send_action(leader.get_action())
            cv2.imshow("teleop", np.hstack([tile(observation["front"], "front (cropped)"),
                                            tile(observation["wrist"], "wrist")]))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frames += 1
            if time.perf_counter() - window >= 5:
                print(f"{frames / (time.perf_counter() - window):.0f} Hz", flush=True)
                frames, window = 0, time.perf_counter()
            time.sleep(max(0.0, period - (time.perf_counter() - started)))
    except KeyboardInterrupt:
        pass
    except ConnectionError as exc:
        print(f"\nStopped, the arm could not be read: {exc}", flush=True)
    finally:
        cv2.destroyAllWindows()
        leader.disconnect()
        robot.disconnect()
        print("Stopped.", flush=True)


if __name__ == "__main__":
    main()
