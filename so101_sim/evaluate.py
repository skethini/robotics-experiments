"""Score a Pi0 checkpoint on the Vaseline task in the MuJoCo twin.

The policy is queried exactly as ``pi0_base_client.py`` queries it on the real
arm: one JPEG front frame and six joint values in, a chunk of joint targets out,
each target held for one 30 Hz control step. Episode ``i`` always uses seed
``seed + i``, so two checkpoints run with the same ``--seed`` see the same jar
positions, lighting and camera jitter.

    python -m so101_sim.evaluate --url https://<job>--8000.hf.jobs --episodes 100 --out outputs/sim_eval/ckpt_a
    python -m so101_sim.evaluate --policy lerobot --policy-path outputs/train/act_vaseline_more/checkpoints/020000/pretrained_model --episodes 100 --out outputs/sim_eval/act_20k
    python -m so101_sim.evaluate --policy replay --replay-episode 20 --episodes 1 --out outputs/sim_eval/replay_20
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from so101_sim.env import CONTROL_HZ, VaselineEnv
from so101_sim.joints import LEROBOT_KEYS

TASK = "Pick up the Vaseline and place it on the book"


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


class HttpPolicy:
    """The cloud Pi0 server from pi0_base_server.py."""

    def __init__(self, url: str, token: str | None, task: str = TASK, timeout: float = 120.0):
        self.url = url.rstrip("/") + "/act"
        self.token = token
        self.task = task
        self.timeout = timeout

    def __call__(self, image_rgb: np.ndarray, state: np.ndarray) -> np.ndarray:
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("Could not encode the frame")
        body = json.dumps({
            "image_jpeg_b64": base64.b64encode(encoded.tobytes()).decode(),
            "state": [float(v) for v in state],
            "task": self.task,
        }).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Server returned {exc.code}: {exc.read().decode(errors='replace')}") from exc
        if "actions" not in payload:
            raise RuntimeError(f"Unexpected server response: {payload}")
        return np.asarray(payload["actions"], dtype=float)


class LeRobotPolicy:
    """Any LeRobot checkpoint (ACT, Pi0, ...) run in this process, e.g. the local ACT runs."""

    def __init__(self, path: str, device: str | None = None, execute_steps: int | None = None, task: str = TASK):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        config = PreTrainedConfig.from_pretrained(path)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        config.device = device
        self.policy = get_policy_class(config.type).from_pretrained(path, config=config).to(device).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )
        image_keys = [k for k, f in config.input_features.items() if f.type.name == "VISUAL"]
        if len(image_keys) != 1:
            raise SystemExit(f"Expected one camera input, the checkpoint has {image_keys}")
        self.image_key = image_keys[0]
        self.task = task
        self.execute_steps = execute_steps or getattr(config, "n_action_steps", None) or 20

    def __call__(self, image_rgb: np.ndarray, state: np.ndarray) -> np.ndarray:
        torch = self.torch
        observation = {
            self.image_key: torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.tensor(np.asarray(state), dtype=torch.float32),
            "task": self.task,
        }
        with torch.inference_mode():
            batch = self.preprocessor(observation)
            chunk = self.policy.predict_action_chunk(batch)[:, : self.execute_steps]
            actions = self.postprocessor(chunk)
        return actions[0].float().cpu().numpy()


class ReplayPolicy:
    """Open-loop actions from one training episode. Checks units and physics, not the model."""

    def __init__(self, actions: np.ndarray, chunk: int = 20):
        self.actions = actions
        self.chunk = chunk
        self.cursor = 0

    def reset(self) -> None:
        self.cursor = 0

    def __call__(self, image_rgb: np.ndarray, state: np.ndarray) -> np.ndarray:
        out = self.actions[self.cursor:self.cursor + self.chunk]
        self.cursor += len(out)
        if len(out) == 0:
            return np.repeat(self.actions[-1:], self.chunk, axis=0)
        return out


def load_episode_actions(dataset: str, episode: int) -> np.ndarray:
    import pandas as pd
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(dataset, repo_type="dataset", allow_patterns=["data/*"]))
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    rows = frames[frames.episode_index == episode].sort_values("frame_index")
    if rows.empty:
        raise SystemExit(f"Episode {episode} is not in {dataset}")
    return np.stack(rows["action"].to_numpy())


def run_episode(env: VaselineEnv, policy, seed: int, max_seconds: float, video_path: Path | None,
                video_scale: float = 0.5, video_every: int = 2, **reset_overrides) -> dict:
    obs = env.reset(seed, **reset_overrides)
    if hasattr(policy, "reset"):
        policy.reset()
    writer = None
    if video_path is not None:
        size = (int(obs["image"].shape[1] * video_scale), int(obs["image"].shape[0] * video_scale))
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), CONTROL_HZ / video_every, size)

    def record(image):
        if writer is not None:
            writer.write(cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), size))

    if writer is not None:
        record(obs["image"])
    max_steps = int(max_seconds * CONTROL_HZ)
    queries = 0
    inference_s = 0.0
    try:
        while env.steps < max_steps and not env.success():
            started = time.perf_counter()
            # obs has no image when the env was built with render=False (replay checks).
            chunk = policy(obs.get("image"), obs["state"])
            inference_s += time.perf_counter() - started
            queries += 1
            for action in chunk:
                env.step(action)
                if writer is not None and env.steps % video_every == 0:
                    record(env.observation()["image"])
                if env.success() or env.steps >= max_steps:
                    break
            # The policy sees the frame after its chunk, as on the real arm.
            obs = env.observation()
    finally:
        if writer is not None:
            writer.release()
    result = env.metrics()
    result.update({"seed": seed, "policy_queries": queries, "mean_inference_s": round(inference_s / max(queries, 1), 3)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=("http", "lerobot", "replay"), default="http")
    parser.add_argument("--url", help="Pi0 server base URL, as passed to pi0_base_client.py")
    parser.add_argument("--policy-path", help="Local LeRobot checkpoint directory (pretrained_model) for --policy lerobot")
    parser.add_argument("--execute-steps", type=int, default=None,
                        help="Actions executed per query for --policy lerobot (default: the checkpoint's n_action_steps)")
    parser.add_argument("--no-token", action="store_true", help="Do not send the Hugging Face token")
    parser.add_argument("--dataset", default="sumedhakethini/so101-vaseline-pi0")
    parser.add_argument("--replay-episode", type=int, default=20)
    parser.add_argument("--jar-from", choices=("grasp", "image"), default="grasp",
                        help="Replay only: put the jar where the demo grasped it (tests physics) "
                             "or where the first frame shows it (also tests the camera)")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--videos", type=int, default=10, help="Record the first N episodes")
    parser.add_argument("--no-randomization", action="store_true")
    args = parser.parse_args()

    if args.policy == "http":
        if not args.url:
            raise SystemExit("--url is required with --policy http")
        token = None
        if not args.no_token:
            from huggingface_hub import get_token

            token = get_token()
        policy = HttpPolicy(args.url, token)
    elif args.policy == "lerobot":
        if not args.policy_path:
            raise SystemExit("--policy-path is required with --policy lerobot")
        policy = LeRobotPolicy(args.policy_path, execute_steps=args.execute_steps)
    else:
        policy = ReplayPolicy(load_episode_actions(args.dataset, args.replay_episode))

    from so101_sim.env import Randomization

    rand = Randomization(0, False, 0, 0, 0, 0, 0, 0, 0) if args.no_randomization else None
    env = VaselineEnv(randomization=rand)
    overrides = {}
    if args.policy == "replay":
        # Put the jar where it was in that demo, and start the arm where the demo started.
        jar_xy, start_state = env.task.for_episode(args.replay_episode, jar_from=args.jar_from)
        overrides = {"jar_xy": jar_xy, "start_state": start_state}
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "episodes.jsonl"
    results = []
    with results_path.open("w") as log:
        for i in range(args.episodes):
            seed = args.seed + i
            video = args.out / f"episode_{i:03d}_seed{seed}.mp4" if i < args.videos else None
            result = run_episode(env, policy, seed, args.max_seconds, video, **overrides)
            result["episode"] = i
            results.append(result)
            log.write(json.dumps(result) + "\n")
            log.flush()
            wins = sum(r["success"] for r in results)
            print(f"[{i + 1}/{args.episodes}] seed {seed}: {result['outcome']:<20} "
                  f"running success {wins}/{len(results)}", flush=True)

    wins = sum(r["success"] for r in results)
    low, high = wilson_interval(wins, len(results))
    summary = {
        "policy": {"http": args.url, "lerobot": args.policy_path}.get(args.policy, f"replay episode {args.replay_episode}"),
        "episodes": len(results),
        "seed": args.seed,
        "successes": wins,
        "success_rate": round(wins / max(len(results), 1), 4),
        "ci95": [round(low, 4), round(high, 4)],
        "outcomes": dict(Counter(r["outcome"] for r in results)),
        "max_seconds": args.max_seconds,
        "joint_keys": list(LEROBOT_KEYS),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
