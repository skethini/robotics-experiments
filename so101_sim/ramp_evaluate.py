"""Score a trained ACT checkpoint on the ramp task in the simulator, with the real success rule.

    python -m so101_sim.ramp_evaluate --repo sumedhakethini/act-vaseline-tape-scratch --revision main --episodes 30

Every checkpoint sees the same pot spots, start poses and lighting (seeds below 10,000, which the demos
never use). This is a check before using the robot. The comparison itself is the 10 real positions.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
from pathlib import Path

import numpy as np

from so101_sim.ramp_env import RampEnv, Randomization


def load(repo: str, revision: str | None, device: str):
    import act_train
    from huggingface_hub import snapshot_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    path = repo
    if not Path(repo).is_dir():  # only the weights: the training state is three times the size
        path = Path(snapshot_download(repo, revision=revision, ignore_patterns=["*training_state*"]))
        if not (path / "config.json").is_file():
            path = sorted(path.glob("checkpoints/*/pretrained_model"))[-1]
        path = str(path)
    config = PreTrainedConfig.from_pretrained(path)
    config.device = device
    if config.pretrained_backbone_weights is None:
        act_train.use_group_norm()  # trained from scratch: see act_train.py
    policy = ACTPolicy.from_pretrained(path, config=config).to(device).eval()
    before, after = make_pre_post_processors(config, pretrained_path=path,
                                             preprocessor_overrides={"device_processor": {"device": device}})
    return policy, before, after


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="Hub model or a local checkpoint folder")
    parser.add_argument("--revision")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=25)
    parser.add_argument("--replan", type=int, default=50, help="Actions to play before looking again (chunks are 100)")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--wide", action="store_true", help="The look-down start pose, pots anywhere in reach and varied looks")
    parser.add_argument("--save", type=Path, help="Write each episode's outcome here as JSON")
    args = parser.parse_args()

    policy, before, after = load(args.repo, args.revision, args.device)
    wide = dataclasses.replace(Randomization.wide(), look_start=1.0) if args.wide else None
    env, results = RampEnv(randomization=wide), []
    for seed in range(args.episodes):
        env.reset(seed)
        while env.steps < args.seconds * 30 and env.landing is None:
            obs = env.observation()
            batch = {f"observation.images.{k}": torch.from_numpy(obs[k].copy()).permute(2, 0, 1).float()[None] / 255 for k in ("front", "wrist")}
            batch["observation.state"] = torch.from_numpy(obs["state"].astype(np.float32))[None]
            with torch.inference_mode():
                chunk = after(policy.predict_action_chunk(before(batch)))[0].cpu().numpy()
            for action in chunk[: args.replan]:
                env.step(action)
                if env.landing is not None:
                    break
        results.append({"seed": seed, "outcome": env.outcome(), "steps": env.steps, "jar": env.jar_start.round(3).tolist(), "ramp_force": round(env.ramp_force, 1)})
        print(f"seed {seed}: {env.outcome()} after {env.steps / 30:.1f} s", flush=True)
    counts = collections.Counter(r["outcome"] for r in results)
    print(f"{counts['success']}/{args.episodes} placed above the tape. {dict(counts)}")
    if args.save:
        args.save.write_text(json.dumps({"repo": args.repo, "revision": args.revision, "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
