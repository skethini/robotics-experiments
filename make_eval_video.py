"""Turn one robot evaluation run (from run_act_robot.py) into a short video with outcomes and success rate.

    python make_eval_video.py outputs/robot_eval/teleop_20261220_161359
    python make_eval_video.py outputs/robot_eval/sim_... --compare outputs/robot_eval/teleop_...

Each try plays at --speed times real speed, front camera beside wrist camera, with a clock showing real
seconds into the try. The outcome you typed appears at the end of each try, and a row of dots keeps the
running score. The last card gives the success rate, and with --compare, the other model's beside it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FPS = 30
W, H = 1920, 1080
VIEW_H = 640
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
GREEN, RED, GREY, WHITE, BG = (46, 160, 67), (207, 58, 48), (90, 90, 90), (240, 240, 240), (18, 18, 20)
LABELS = {"success": "Placed above the tape", "below_tape": "Released below the tape", "off_ramp": "Landed off the ramp",
          "not_picked_up": "Never picked it up", "held_not_released": "Picked up, never released",
          "dropped_before_ramp": "Dropped before the ramp", "stopped_unsafe": "Stopped by hand"}
TRAINED_ON = {"teleop": "50 teleoperated demos", "sim": "1,000 simulated demos"}


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def load_run(folder: Path) -> tuple[dict, pd.DataFrame]:
    results = json.loads((folder / "results.json").read_text())
    episodes = pd.concat(map(pd.read_parquet, sorted((folder / "dataset/meta/episodes").glob("*/*.parquet"))))
    return results, episodes.set_index("episode_index")


def frames(video: Path, start: float, seconds: float, every: int, height: int):
    """Decode one episode's span, keeping every `every`-th frame, scaled to `height`."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
    w, h = map(int, probe.strip().split(","))
    width = round(w * height / h / 2) * 2
    command = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(video),
               "-vf", f"select='not(mod(n\\,{every}))',scale={width}:{height}", "-fps_mode", "passthrough",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def centered(draw, y, text, size, fill=WHITE, bold=False):
    f = font(size, bold)
    draw.text(((W - draw.textlength(text, font=f)) / 2, y), text, font=f, fill=fill)


def card(lines: list[tuple[str, int, tuple, bool]]) -> Image.Image:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    y = (H - sum(size * 1.5 for _, size, _, _ in lines)) / 2
    for text, size, fill, bold in lines:
        centered(draw, y, text, size, fill, bold)
        y += size * 1.5
    return image


def dots(draw, outcomes: list[str | None], current: int | None) -> None:
    n, r, gap = len(outcomes), 22, 70
    x0 = (W - (n - 1) * gap) / 2
    for i, outcome in enumerate(outcomes):
        x, y = x0 + i * gap, 980
        fill = GREY if outcome is None else GREEN if outcome == "success" else RED
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=WHITE if i == current else None, width=4)
        draw.text((x, y), str(i + 1), font=font(20, True), fill=WHITE, anchor="mm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--compare", type=Path, help="Another run, shown beside this one on the last card")
    parser.add_argument("--speed", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    results, episodes = load_run(args.run)
    model, trials = results["model"], results["trials"]
    out = args.out or args.run / f"{model}_robot_eval.mp4"
    writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                               "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)

    def show(image: Image.Image, seconds: float) -> None:
        data = np.asarray(image, np.uint8).tobytes()
        for _ in range(round(seconds * FPS)):
            writer.stdin.write(data)

    wins = sum(t["outcome"] == "success" for t in trials)
    show(card([(f"{model.capitalize()} model on the real SO-101", 64, WHITE, True),
               (f"ACT from scratch, trained on {TRAINED_ON.get(model, model)}", 40, WHITE, False),
               ("Task: place the Vaseline on the ramp above the tape", 40, WHITE, False),
               (f"{len(trials)} jar positions · each try shown at {args.speed}× speed", 32, (170, 170, 170), False)]), 3.5)

    done: list[str | None] = [None] * len(trials)
    for i, trial in enumerate(trials):
        episode = episodes.loc[trial["episode"]]
        views = []
        for camera in ("front", "wrist"):
            key = f"videos/observation.images.{camera}/"
            video = args.run / "dataset" / (f"videos/observation.images.{camera}/chunk-{int(episode[key + 'chunk_index']):03d}/"
                                            f"file-{int(episode[key + 'file_index']):03d}.mp4")
            start, end = episode[key + "from_timestamp"], episode[key + "to_timestamp"]
            views.append(frames(video, start, end - start, args.speed, VIEW_H))
        count = min(len(v) for v in views)
        widths = [v.shape[2] for v in views]
        x0 = (W - sum(widths) - 20) // 2
        for k in range(count):
            image = Image.new("RGB", (W, H), BG)
            image.paste(Image.fromarray(views[0][k]), (x0, 170))
            image.paste(Image.fromarray(views[1][k]), (x0 + widths[0] + 20, 170))
            draw = ImageDraw.Draw(image)
            draw.text((60, 45), f"{model.capitalize()} model · position {trial['position']} of {len(trials)}", font=font(48, True), fill=WHITE)
            elapsed = k * args.speed / FPS
            clock = f"t = {elapsed:4.1f} s / {count * args.speed / FPS:.0f} s   ({args.speed}× speed)"
            draw.text((W - 60, 52), clock, font=font(40), fill=WHITE, anchor="ra")
            draw.text((x0, 170 + VIEW_H + 12), "front camera", font=font(26), fill=(170, 170, 170))
            draw.text((x0 + widths[0] + 20, 170 + VIEW_H + 12), "wrist camera", font=font(26), fill=(170, 170, 170))
            dots(draw, done, i)
            writer.stdin.write(np.asarray(image, np.uint8).tobytes())
        done[i] = trial["outcome"]
        ok = trial["outcome"] == "success"
        banner = image.copy()
        draw = ImageDraw.Draw(banner)
        draw.rectangle((0, 400, W, 560), fill=GREEN if ok else RED)
        so_far = sum(o == "success" for o in done[: i + 1])
        centered(draw, 425, ("Success: " if ok else "Miss: ") + LABELS.get(trial["outcome"], trial["outcome"]).lower(), 64, WHITE, True)
        centered(draw, 500, f"{so_far} of {i + 1} so far", 36)
        dots(draw, done, None)
        show(banner, 1.0)

    lines = [(f"{model.capitalize()} model: {wins} of {len(trials)} placed above the tape", 64, WHITE, True),
             (f"{100 * wins / len(trials):.0f}% success on the real robot", 48, GREEN if wins else RED, True)]
    if args.compare:
        other, _ = load_run(args.compare)
        ow = sum(t["outcome"] == "success" for t in other["trials"])
        lines += [("", 30, WHITE, False),
                  (f"{other['model'].capitalize()} model, same positions: {ow} of {len(other['trials'])} ({100 * ow / len(other['trials']):.0f}%)", 44, WHITE, False)]
    misses = pd.Series([t["outcome"] for t in trials if t["outcome"] != "success"]).value_counts()
    if len(misses):
        lines += [("", 30, WHITE, False), ("Misses: " + ", ".join(f"{LABELS.get(k, k).lower()} ×{v}" for k, v in misses.items()), 32, (170, 170, 170), False)]
    show(card(lines), 5.0)
    writer.stdin.close()
    writer.wait()
    print(out)


if __name__ == "__main__":
    main()
