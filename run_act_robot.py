"""Run a trained ACT model on the real SO-101 for the Vaseline-above-the-tape task, and log each trial.

    python run_act_robot.py --model teleop      # trained on the 50 teleoperated demos
    python run_act_robot.py --model cotrain     # teleoperated + varied simulated demos, new start pose
    python run_act_robot.py --model sim         # trained on the 1,000 simulated demos

Success is the same rule as everywhere else: the Vaseline is released on the ramp, fully uphill of the
tape. Hovering does not count; rolling back down afterwards does not undo it. Use the same 10 marked jar
positions, in the same order, for every model, so the scores can be compared.

Each trial: put the jar at position N, press Enter, and the arm lifts, swings over the ramp and lowers into the usual start pose, then the
model drives it for --seconds. Ctrl-C at any time freezes the arm where it is. Then type the outcome.
The results go to outputs/robot_eval/ after every trial, so stopping early loses nothing.

Every trial is also recorded as a LeRobot dataset in the same folder: both camera videos, the joint
readings and the commands the model sent, 30 times a second, with the same features as the demos.
Failed and stopped trials are kept too: this is the deployment data. results.json says which episode
is which position and outcome.

Safety, on top of the freeze:
- On connecting, the arm holds where it is (no lunge to an old goal).
- Every command moves each joint at most --max-step degrees from the last one. The demos move under
  3 degrees per frame 99% of the time, so this only stops a sudden jump, not normal motion.
- Commands are kept inside the joint ranges the demos used, plus 10 degrees.
- At the end the arm glides back to the start pose before torque goes off. Torque off lets it sag, so
  keep a hand near it then.

Cameras come through so101_camera, so the model sees the same cropped front view as in training.
Run from Terminal.app with run_act_robot.command.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from so101_camera import FrontCropCameraConfig, WristCameraConfig
from so101_sim.joints import LEROBOT_KEYS
from teleop_practice import FOLLOWER_PORT, hold_in_place

HERE = Path(__file__).parent
REPO = "sumedhakethini/act-vaseline-tape-scratch"
MODELS = {"teleop": "main", "sim": "sim-1000", "cotrain": "teleop-sim-wide-2000"}  # branch of REPO holding each model
FPS = 30
DEMOS = json.loads((HERE / "so101_sim/assets/ramp/demo_poses.json").read_text())
START = np.median([d["start"] for d in DEMOS], axis=0)  # the ready pose the real demos began from
# Joint limits for commands: what the 50 real demos used, plus a margin.
LOW = np.array([-114.7, -84.7, -96.1, -23.0, -168.6, 0.0]) - 10
HIGH = np.array([80.0, 58.6, 90.4, 101.6, 93.1, 68.1]) + 10
# The pan hits its hard stop at about -116.4. On 2026-12-20 the sim model commanded down to -124.7 and
# held the motor against the stop for 43 s in all, so pan stops just short of it. The demos never go past -114.7.
LOW[0] = -115.5
# Resetting goes around the ramp instead of through it: the start pose rests 1.5 cm from the ramp, and a
# straight glide from where a try ended scraped it in the MuJoCo twin for 14 of the 20 tries of 2026-12-20
# (and moved the real ramp). So: lift shoulder, elbow and wrist to RAISED where the arm is, swing pan over at
# that height, come down to HOVER (the gripper 9 cm straight above its start spot), then settle. In the twin
# this kept every one of those 20 resets at least 1.5 cm off the ramp once the arm had lifted off it.
RAISED = np.array([-70.0, 10.0, 20.0])  # shoulder_lift, elbow_flex, wrist_flex
# The cotrain model starts where most of its simulated demos did: high, wrist camera looking down on the mat.
STARTS = {"cotrain": np.array([-4.0, -52.5, 21.5, 98.0, -85.0, 0.7])}  # LOOK in so101_sim/ramp_env.py
HOVER = START.copy()
HOVER[1:4] = [-34.7, 34.2, 101.3]
OUTCOMES = {"s": "success", "b": "below_tape", "o": "off_ramp", "n": "not_picked_up",
            "t": "touched_not_picked_up", "h": "held_not_released", "d": "dropped_before_ramp", "x": "stopped_unsafe"}


def download(name: str) -> Path:
    from huggingface_hub import snapshot_download

    folder = HERE / "outputs/models" / f"act_{name}"
    # Only the final weights: the repo also holds every checkpoint and its optimizer state.
    snapshot_download(REPO, revision=MODELS[name], local_dir=folder, ignore_patterns=["checkpoints/**", "train.log"])
    return folder


def joints(observation: dict) -> np.ndarray:
    return np.array([observation[k] for k in LEROBOT_KEYS], dtype=np.float32)


class Arm:
    """Sends commands with the per-step and range limits applied, and remembers the last one."""

    def __init__(self, robot, max_step: float, start: np.ndarray = START):
        self.robot, self.max_step, self.start = robot, max_step, start
        self.last = joints(robot.get_observation())

    def send(self, target: np.ndarray) -> None:
        step = np.clip(np.asarray(target, np.float32) - self.last, -self.max_step, self.max_step)
        self.last = np.clip(self.last + step, LOW, HIGH)
        self.robot.send_action(dict(zip(LEROBOT_KEYS, self.last.tolist())))

    def freeze(self) -> None:
        present = joints(self.robot.get_observation())
        self.last = present
        self.robot.send_action(dict(zip(LEROBOT_KEYS, present.tolist())))

    def reset(self) -> None:
        """Back to the start pose by way of RAISED and HOVER, so the arm never sweeps low across the ramp."""
        if np.abs(self.last - self.start).max() < 1:  # already there
            return
        if np.abs(self.last[:4] - START[:4]).max() < 15:  # still by the start spot: straight up first
            self.glide(HOVER, seconds=1.5)
        up = self.last.copy()
        up[1:4] = RAISED
        over = self.start.copy()
        over[1:4] = RAISED
        for target in (up, over, HOVER, START) if self.start is START else (up, over, self.start):
            self.glide(target, seconds=1.5)

    def glide(self, target: np.ndarray, seconds: float = 3.0, max_step: float = 1.5) -> None:
        start = self.last.copy()
        steps = max(1, round(seconds * FPS))
        for i in range(1, steps + 1):
            t = i / steps
            goal = start + (target - start) * t * t * (3 - 2 * t)
            self.last = self.last + np.clip(goal - self.last, -max_step, max_step)
            self.robot.send_action(dict(zip(LEROBOT_KEYS, self.last.tolist())))
            time.sleep(1 / FPS)
        while np.abs(target - self.last).max() > 1e-3:  # finish anything the step cap held back
            self.last = self.last + np.clip(target - self.last, -max_step, max_step)
            self.robot.send_action(dict(zip(LEROBOT_KEYS, self.last.tolist())))
            time.sleep(1 / FPS)


def batch_from(observation: dict) -> dict:
    import torch

    batch = {f"observation.images.{k}": torch.from_numpy(np.ascontiguousarray(observation[k])).permute(2, 0, 1).float()[None] / 255
             for k in ("front", "wrist")}
    batch["observation.state"] = torch.from_numpy(joints(observation))[None]
    return batch


def run_trial(arm: Arm, policy, before, after, seconds: float, replan: int, record) -> float:
    """Drive the arm with the model until the time is up, recording every tick. Returns the time run.

    Each tick reads the cameras and joints, sends the next action, and records both as one frame.
    Every `replan` ticks the model looks at that tick's reading and plans the next actions.
    """
    import torch

    policy.reset()
    started = next_at = time.perf_counter()
    chunk = []
    for tick in range(round(seconds * FPS)):
        observation = arm.robot.get_observation()
        if tick % replan == 0:
            with torch.inference_mode():
                chunk = list(after(policy.predict_action_chunk(before(batch_from(observation))))[0].cpu().numpy())
            next_at = max(next_at, time.perf_counter())  # thinking time is a pause, not a reason to rush
        arm.send(chunk.pop(0))
        record(observation, arm.last)
        next_at += 1 / FPS
        time.sleep(max(0.0, next_at - time.perf_counter()))
    return time.perf_counter() - started


def ask_outcome() -> str:
    keys = ", ".join(f"{k} = {v}" for k, v in OUTCOMES.items())
    while True:
        answer = input(f"Outcome? {keys}: ").strip().lower()
        if answer in OUTCOMES:
            return OUTCOMES[answer]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--trials", type=int, default=15, help="One per marked jar position (15 marks since 2026-12-21)")
    parser.add_argument("--first", type=int, default=1, help="Position to start from, to resume a stopped run")
    parser.add_argument("--seconds", type=float, default=25.0, help="How long the model drives in each trial (25 s; the 2026-12-21 evening teleop and sim runs used 40)")
    parser.add_argument("--replan", type=int, default=50, help="Actions played before looking again (chunks are 100)")
    parser.add_argument("--max-step", type=float, default=6.0, help="Largest joint change per command, degrees")
    args = parser.parse_args()

    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    from so101_sim.ramp_evaluate import load
    from so101_sim.ramp_generate import FEATURES, TASK

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading the {args.model} model ({REPO}, branch {MODELS[args.model]}) on {device}.", flush=True)
    policy, before, after = load(str(download(args.model)), None, device)

    out = HERE / "outputs/robot_eval" / f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    dataset = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=FPS, features=FEATURES, root=out / "dataset",
                                    robot_type="so_follower", use_videos=True, image_writer_threads=4,
                                    streaming_encoding=True)

    def record(observation: dict, action: np.ndarray) -> None:
        dataset.add_frame({"observation.images.front": observation["front"], "observation.images.wrist": observation["wrist"],
                           "observation.state": joints(observation), "action": action.astype(np.float32), "task": TASK})

    log = {"model": args.model, "repo": REPO, "branch": MODELS[args.model], "seconds": args.seconds,
           "replan": args.replan, "max_step": args.max_step, "trials": []}

    robot = SO101Follower(SO101FollowerConfig(
        port=FOLLOWER_PORT, id="my_follower_arm",
        cameras={"front": FrontCropCameraConfig(fps=FPS), "wrist": WristCameraConfig(fps=FPS)}))
    configure = robot.configure
    robot.configure = lambda: (hold_in_place(robot), configure())
    print("Connecting. The arm will hold still.", flush=True)
    robot.connect()
    arm = Arm(robot, args.max_step, STARTS.get(args.model, START))
    with torch.inference_mode():  # the first prediction is slow; take that pause now, with the arm still
        policy.predict_action_chunk(before(batch_from(robot.get_observation())))
    try:
        for position in range(args.first, args.first + args.trials):
            answer = input(f"\nPosition {position}: put the jar there, clear the arm's path, and press Enter "
                           "(q then Enter to finish). ").strip().lower()
            if answer == "q":
                break
            print("Going to the start pose (lift, swing over, lower).", flush=True)
            arm.reset()
            print(f"Running the model for {args.seconds:.0f} s. Ctrl-C freezes the arm.", flush=True)
            ran, stopped, started = 0.0, False, time.perf_counter()
            try:
                ran = run_trial(arm, policy, before, after, args.seconds, args.replan, record)
            except KeyboardInterrupt:
                arm.freeze()
                stopped, ran = True, time.perf_counter() - started
                print("\nFrozen.", flush=True)
            episode = None
            if dataset.has_pending_frames():
                episode = dataset.num_episodes
                dataset.save_episode()
            outcome = ask_outcome()
            note = input("Note (optional, Enter to skip): ").strip()
            log["trials"].append({"position": position, "episode": episode, "outcome": outcome,
                                  "stopped_by_hand": stopped, "seconds": round(ran, 1), "note": note})
            (out / "results.json").write_text(json.dumps(log, indent=1) + "\n")
            wins = sum(t["outcome"] == "success" for t in log["trials"])
            print(f"{outcome}. So far {wins}/{len(log['trials'])} above the tape.", flush=True)
            print("Take the jar out of the gripper if it is holding it. The arm goes back to the start pose when "
                  "you start the next position.", flush=True)
    except KeyboardInterrupt:
        arm.freeze()
        print("\nStopped.")
    finally:
        input("Keep a hand near the arm: torque goes off next and it will sag. Press Enter. ")
        robot.disconnect()
        print("Finishing the videos.", flush=True)
        dataset.finalize()
    wins = sum(t["outcome"] == "success" for t in log["trials"])
    print(f"\n{args.model}: {wins}/{len(log['trials'])} placed above the tape. Saved in {out}, recordings in {out / 'dataset'}")


if __name__ == "__main__":
    main()
