"""Generate scripted sim demos as a LeRobot dataset, and mix them with the real demos.

Each episode runs ``ScriptedPolicy`` with the evaluation randomization (tin and book
placement, start pose, lighting, camera jitter) and records exactly what the real dataset
records: the 1280x720 front image, the six follower joint values, and the six joint targets,
at 30 fps. Only episodes that end with the tin resting on the book are kept; the physics is
dry-run first, so failed seeds cost no rendering.

Sim episodes get their own task string, so a language-conditioned policy (Pi0) can tell the
two sources apart and the real prompt stays tied to real images. ACT ignores the task.

    python -m so101_sim.generate demos --episodes 200 --out outputs/sim_demos
    python -m so101_sim.generate mix --sim outputs/sim_demos --sim-fraction 0.25 --out outputs/vaseline_real_sim

Then train on the mixed dataset as on the real one, for example
``lerobot-train --dataset.repo_id=local/vaseline_real_sim --dataset.root=outputs/vaseline_real_sim ...``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from so101_sim.env import CONTROL_HZ, VaselineEnv
from so101_sim.joints import LEROBOT_KEYS
from so101_sim.scripted import ScriptedPolicy

REAL_DATASET = "sumedhakethini/so101-vaseline-pi0"
REAL_TASK = "Pick up the Vaseline and place it on the book"
SIM_TASK = "Pick up the Vaseline and place it on the book (simulation)"
MAX_STEPS = 1200  # 40 s; scripted episodes take about 19 s

FEATURES = {
    "action": {"dtype": "float32", "shape": (6,), "names": list(LEROBOT_KEYS)},
    "observation.state": {"dtype": "float32", "shape": (6,), "names": list(LEROBOT_KEYS)},
    "observation.images.front": {"dtype": "video", "shape": (720, 1280, 3), "names": ["height", "width", "channels"]},
}


def rollout(env: VaselineEnv, policy: ScriptedPolicy, seed: int, record=None) -> str:
    """One scripted episode. With ``record(image, state, action)``, also renders each frame."""
    env.reset(seed)
    policy.reset()
    while not policy.done and env.steps < MAX_STEPS:
        state = env.state()
        action = policy.next_action()
        if record is not None:
            record(env.render(), state, action)
        env.step(action)
    return env.outcome()


def generate(out: Path, episodes: int, seed: int, task: str, repo_id: str) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if out.exists():
        raise SystemExit(f"{out} already exists; pick a new --out or delete it")
    env = VaselineEnv()
    policy = ScriptedPolicy(env)
    dataset = LeRobotDataset.create(repo_id=repo_id, fps=CONTROL_HZ, features=FEATURES, root=out,
                                    robot_type="so_follower", use_videos=True, image_writer_threads=4)
    log = []
    kept, tried = 0, 0
    started = time.time()
    while kept < episodes:
        s = seed + tried
        tried += 1
        if tried > episodes * 3:
            raise SystemExit(f"Only {kept} of {tried} scripted episodes succeeded; check the scene")
        # Physics is the same with or without rendering, so dry-run first and render only keepers.
        outcome = rollout(env, policy, s)
        if outcome != "success":
            log.append({"seed": s, "kept": False, "outcome": outcome})
            print(f"seed {s}: {outcome}, skipped", flush=True)
            continue

        def record(image, state, action):
            dataset.add_frame({
                "observation.images.front": image,
                "observation.state": np.asarray(state, np.float32),
                "action": np.asarray(action, np.float32),
                "task": task,
            })

        outcome = rollout(env, policy, s, record=record)
        if outcome != "success":  # should not happen: same seed, same physics
            dataset.clear_episode_buffer()
            log.append({"seed": s, "kept": False, "outcome": outcome, "note": "differed on the recorded run"})
            continue
        dataset.save_episode()
        kept += 1
        log.append({"seed": s, "kept": True, "frames": env.steps, **policy.plan_info})
        rate = (time.time() - started) / kept
        print(f"[{kept}/{episodes}] seed {s}: {env.steps} frames, {rate:.0f} s per kept episode", flush=True)
    dataset.finalize()
    (out / "meta" / "generation.json").write_text(json.dumps(
        {"task": task, "seed": seed, "kept": kept, "tried": tried, "episodes": log}, indent=1) + "\n")
    print(f"Kept {kept} of {tried} scripted episodes in {out}")


def mix(real: str, real_root: Path | None, sim: Path, sim_fraction: float, out: Path, repo_id: str) -> None:
    from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if out.exists():
        raise SystemExit(f"{out} already exists; pick a new --out or delete it")
    if not 0 < sim_fraction < 1:
        raise SystemExit("--sim-fraction must be between 0 and 1")
    real_ds = LeRobotDataset(real, root=real_root)
    sim_ds = LeRobotDataset("local/sim_demos", root=sim)
    # Frames, not episodes: sim episodes are a little longer than the real ones.
    wanted_frames = real_ds.num_frames * sim_fraction / (1 - sim_fraction)
    lengths = np.array([int(sim_ds.meta.episodes[i]["length"]) for i in range(sim_ds.num_episodes)])
    keep = int(np.argmin(np.abs(np.concatenate([[0], np.cumsum(lengths)]) - wanted_frames)))
    keep = max(1, keep)
    if keep < sim_ds.num_episodes:
        subset_dir = out.parent / f"{out.name}_sim_subset"
        sim_ds = delete_episodes(sim_ds, list(range(keep, sim_ds.num_episodes)), output_dir=subset_dir,
                                 repo_id="local/sim_subset")
    # Real and sim videos are encoded with different settings and cannot be joined into one
    # mp4, so each source keeps its own video files.
    merged = merge_datasets([real_ds, sim_ds], output_repo_id=repo_id, output_dir=out, concatenate_videos=False)
    sim_frames = int(lengths[:keep].sum())
    share = sim_frames / (sim_frames + real_ds.num_frames)
    print(f"Merged {real_ds.num_episodes} real and {keep} sim episodes into {out}: "
          f"{merged.num_frames} frames, {share:.0%} from the sim")
    if keep == sim_ds.num_episodes and share < sim_fraction - 0.02:
        print(f"Not enough sim episodes for {sim_fraction:.0%}; generate more for the full share.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    demos = sub.add_parser("demos", help="Record scripted sim demos")
    demos.add_argument("--episodes", type=int, default=200)
    demos.add_argument("--seed", type=int, default=100_000, help="Far from the evaluation seeds (1000+)")
    demos.add_argument("--task", default=SIM_TASK)
    demos.add_argument("--repo-id", default="local/sim_demos")
    demos.add_argument("--out", type=Path, required=True)
    mixer = sub.add_parser("mix", help="Merge real and sim demos at a target share of sim frames")
    mixer.add_argument("--real", default=REAL_DATASET)
    mixer.add_argument("--real-root", type=Path, default=None, help="Local copy of the real dataset, if any")
    mixer.add_argument("--sim", type=Path, required=True)
    mixer.add_argument("--sim-fraction", type=float, default=0.25)
    mixer.add_argument("--repo-id", default="local/vaseline_real_sim")
    mixer.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "demos":
        generate(args.out, args.episodes, args.seed, args.task, args.repo_id)
    else:
        mix(args.real, args.real_root, args.sim, args.sim_fraction, args.out, args.repo_id)


if __name__ == "__main__":
    main()
