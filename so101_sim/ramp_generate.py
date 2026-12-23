"""Record scripted ramp demos as a LeRobot dataset with the same features as so101-vaseline-tape.

    python -m so101_sim.ramp_generate --episodes 50 --out outputs/ramp_sim_50
    python -m so101_sim.ramp_generate --merge outputs/part0 outputs/part1 --out outputs/ramp_sim

Only episodes where the pot is released and lands fully uphill of the tape are kept, and where the arm
never leans on the ramp. The physics is dry-run first, so failed seeds cost no rendering. For speed, run
several processes with different ``--seed`` values and merge the parts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from so101_sim.joints import LEROBOT_KEYS
from so101_sim.ramp_env import CONTROL_HZ, RampEnv, Randomization
from so101_sim.ramp_human import HumanPolicy
from so101_sim.ramp_scripted import RampPolicy, rollout

TASK = "Place the Vaseline on the ramp above the tape"
JOINTS = {"dtype": "float32", "shape": (6,), "names": list(LEROBOT_KEYS)}


def image(height, width):
    return {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}


FEATURES = {"action": JOINTS, "observation.state": JOINTS,
            "observation.images.front": image(672, 800), "observation.images.wrist": image(720, 1280)}


def generate(out: Path, episodes: int, seed: int, wide: bool = False, human: float = 0.0) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if out.exists():
        raise SystemExit(f"{out} already exists; pick a new --out or delete it")
    env = RampEnv(randomization=Randomization.wide() if wide else None)
    policy = HumanPolicy(env, human) if human else RampPolicy(env)
    dataset = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=CONTROL_HZ, features=FEATURES, root=out,
                                    robot_type="so_follower", use_videos=True, streaming_encoding=True, encoder_threads=2, encoder_queue_maxsize=60)

    def record(obs, action):
        dataset.add_frame({"observation.images.front": obs["front"], "observation.images.wrist": obs["wrist"],
                           "observation.state": obs["state"].astype(np.float32),
                           "action": np.asarray(action, np.float32), "task": TASK})

    log, kept, tried, started = [], 0, 0, time.time()
    while kept < episodes:
        if tried > 10 + episodes * 4:
            raise SystemExit(f"Only {kept} of {tried} scripted episodes succeeded; check the scene")
        s, tried = seed + tried, tried + 1
        outcome = rollout(env, policy, s)
        if outcome == "success" and rollout(env, policy, s, record=record) != "success":
            dataset.clear_episode_buffer()
            outcome = "differed_when_recorded"
        log.append({"seed": s, "kept": outcome == "success", "outcome": outcome, "frames": env.steps,
                    "jar_start": env.jar_start.round(3).tolist(), **policy.info})
        if outcome == "success":
            dataset.save_episode()
            kept += 1
            print(f"[{kept}/{episodes}] seed {s}: {env.steps} frames, {(time.time() - started) / kept:.0f} s per episode", flush=True)
    dataset.finalize()
    (out / "meta" / "generation.json").write_text(json.dumps({"seed": seed, "kept": kept, "tried": tried, "episodes": log}, indent=1) + "\n")
    print(f"Kept {kept} of {tried} scripted episodes in {out}")


def merge(parts: list[Path], out: Path) -> None:
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if out.exists():
        raise SystemExit(f"{out} already exists; pick a new --out or delete it")
    merged = merge_datasets([LeRobotDataset(f"local/{p.name}", root=p) for p in parts], output_repo_id=f"local/{out.name}", output_dir=out)
    logs = [json.loads((p / "meta" / "generation.json").read_text()) for p in parts if (p / "meta" / "generation.json").is_file()]
    (out / "meta" / "generation.json").write_text(json.dumps(logs, indent=1) + "\n")
    print(f"{out}: {merged.num_episodes} episodes, {merged.num_frames} frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100_000, help="First seed; keep evaluation seeds (below 10,000) out")
    parser.add_argument("--wide", action="store_true", help="More pot spots and looks, the look-down start pose, and recoveries")
    parser.add_argument("--human", type=float, default=0.0, help="Try this share as varied human demos instead of scripted ones")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--merge", type=Path, nargs="+", help="Join these datasets instead of generating")
    args = parser.parse_args()
    if args.merge:
        merge(args.merge, args.out)
    else:
        generate(args.out, args.episodes, args.seed, args.wide, args.human)


if __name__ == "__main__":
    main()
