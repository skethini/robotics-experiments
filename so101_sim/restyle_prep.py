"""Make the inputs for sim-to-real restyling of simulated ramp demos with Cosmos3-Nano-Sim-Transfer.

    python -m so101_sim.restyle_prep --dataset DIR --episodes 0 1 2 --out DIR

DIR is a downloaded copy of a simulated demo set (e.g. branch sim-1000), which holds each episode's seed
in meta/generation.json. Each episode is re-run from its seed, so the arm and pot move exactly as in
the demo, and for both cameras this writes, at the model's 832x480 16:9 canvas and 30 fps:

    <camera>_rgb.mp4     the sim picture (the front one uncropped, so it is 16:9 like the model wants)
    <camera>_depth.mp4   exact depth from the simulator, near bright and far dark, as in NVIDIA's samples
    <camera>_edge.mp4    Canny edges (100, 200) of the sim picture at 832x480, as the model card describes

Frame counts are padded to 1 + 4n by repeating the last frame; meta.json records the real length.
The re-run is checked against the stored demo: the stored front frames must match the replayed ones.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101_camera import CROP
from so101_sim.ramp_env import GEOM_TYPE, RampEnv
from so101_sim.ramp_scripted import RampPolicy, rollout
from so101_sim.scene import HEIGHT, WIDTH

SIZE = (832, 480)


def full_front(env: RampEnv) -> np.ndarray:
    """RampEnv.render_front without the crop: sim arm and pot over the whole real photo, 1280x720."""
    m, r = env.model, env.renderer
    color = env._draw("front", env.front_opt).astype(np.float32) / 255
    r.enable_segmentation_rendering()
    seg = env._draw("front", env.front_opt)
    r.disable_segmentation_rendering()
    cast = m.light_castshadow.copy()
    m.light_castshadow[:] = 0
    lit = env._draw("front", env.front_opt).astype(np.float32) / 255
    m.light_castshadow[:] = cast
    geom, is_geom = seg[..., 0], seg[..., 1] == GEOM_TYPE
    drawn, surface = is_geom & env.drawn_lut[geom], is_geom & env.surface_lut[geom]
    shade = np.ones(drawn.shape, np.float32)
    shade[surface] = np.clip((color.mean(2)[surface] + 0.02) / (lit.mean(2)[surface] + 0.02), 0.55, 1)
    shade = cv2.GaussianBlur(shade, (0, 0), 7)
    out = env.full_plate * shade[..., None]
    alpha = cv2.GaussianBlur(drawn.astype(np.float32), (0, 0), 0.8)[..., None]
    out = out * (1 - alpha) + np.clip(color * env.look["arm_gain"], 0, 1) * alpha
    if env.look["cable"]:  # the cable is drawn in crop coordinates: draw it there, then paste back
        box = out[env.box].copy()
        env._draw_cable(box)
        out[env.box] = box
    dx, dy = env.look["shift"]
    out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out * env.look["gain"] * 255, 0, 255).astype(np.uint8)


def depth(env: RampEnv, camera: str, option, shift=(0.0, 0.0)) -> np.ndarray:
    r = env.renderer
    r.enable_depth_rendering()
    d = env._draw(camera, option).astype(np.float32)
    r.disable_depth_rendering()
    if any(shift):
        d = cv2.warpAffine(d, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    return d


def encode_depth(frames: list[np.ndarray], box=(slice(None), slice(None))) -> list[np.ndarray]:
    """Inverse depth, scaled over the whole clip so near is white and far is black (NVIDIA's samples).

    The range comes from `box` only: for the front camera that is the crop, so the side wall right by
    the camera, which training never sees, does not squash the arm and ramp into one grey.
    """
    inv = [1.0 / np.maximum(f, 1e-3) for f in frames]
    low, high = np.percentile(np.stack([i[box] for i in inv[::10]]), [1, 99.5])
    return [np.repeat((np.clip((i - low) / (high - low), 0, 1) * 255).astype(np.uint8)[..., None], 3, 2) for i in inv]


def write(path: Path, frames: list[np.ndarray]) -> None:
    n = len(frames)
    frames = frames + [frames[-1]] * ((1 - n) % 4)  # pad to 1 + 4k
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
                             "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed writing {path}")


def resize(img, nearest=False):
    return cv2.resize(img, SIZE, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def edges(rgb_small: np.ndarray) -> np.ndarray:
    e = cv2.Canny(cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY), 100, 200)
    return np.repeat(e[..., None], 3, 2)


def seeds(dataset: Path) -> list[int]:
    parts = json.loads((dataset / "meta/generation.json").read_text())
    return [e["seed"] for part in parts for e in part["episodes"] if e["kept"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Compare replayed front frames with the stored video")
    args = parser.parse_args()

    all_seeds = seeds(args.dataset)
    env = RampEnv()
    env.full_plate = cv2.imread(str(Path(__file__).parent / "assets/ramp/plate.png"))[..., ::-1].astype(np.float32) / 255
    policy = RampPolicy(env)
    for ep in args.episodes:
        seed = all_seeds[ep]
        clips = {k: [] for k in ("front_rgb", "front_depth", "wrist_rgb", "wrist_depth")}
        crops = []

        def record(obs, action):
            front = full_front(env)
            crops.append(obs["front"])
            clips["front_rgb"].append(resize(front))
            clips["front_depth"].append(depth(env, "front", env.front_opt, env.look["shift"]))
            clips["wrist_rgb"].append(resize(obs["wrist"]))
            env.model.mat_emission[env.robot_mats] = 0.35
            clips["wrist_depth"].append(depth(env, "wrist_cam", env.wrist_opt))
            env.model.mat_emission[env.robot_mats] = env.emission0

        outcome = rollout(env, policy, seed, record=record)
        folder = args.out / f"episode_{ep:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        for cam in ("front", "wrist"):
            write(folder / f"{cam}_rgb.mp4", clips[f"{cam}_rgb"])
            box = env.box if cam == "front" else (slice(None), slice(None))
            write(folder / f"{cam}_depth.mp4", [resize(d) for d in encode_depth(clips[f"{cam}_depth"], box)])
            write(folder / f"{cam}_edge.mp4", [edges(f) for f in clips[f"{cam}_rgb"]])
        # Where the 800x672 crop sits inside the 832x480 canvas, to cut the restyled front back out.
        sx, sy = SIZE[0] / WIDTH, SIZE[1] / HEIGHT
        meta = {"episode": ep, "seed": seed, "outcome": outcome, "frames": len(crops),
                "front_crop_in_canvas": [CROP["x"] * sx, CROP["y"] * sy, CROP["width"] * sx, CROP["height"] * sy]}
        if args.check:
            np.save(folder / "replayed_front_crops.npy", np.stack(crops[::30]))
        (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"episode {ep}: seed {seed}, {outcome}, {len(crops)} frames -> {folder}", flush=True)


if __name__ == "__main__":
    main()
