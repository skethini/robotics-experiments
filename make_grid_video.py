"""Short, postable videos of robot evaluation runs: every try at once, in a grid.

    python make_grid_video.py outputs/robot_eval/teleop_... outputs/robot_eval/sim_...

For each run: a headline saying what the model was trained on, above all tries playing together in real time
from the front camera, one tile per marked position. Touched, placed and dropped labels appear at the top of a tile when they happen; the other
outcomes appear for the last OUTCOMES_S seconds. --join NAME puts all the runs in one grid, for a test that was
recorded in parts. Only the first --length seconds of longer tries are shown, while the
outcomes are those of the full tries. Videos go to outputs/videos/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from make_eval_video import BG, FPS, GREEN, RED, WHITE, font, frames, load_run

COLS, TILE_W, TILE_H = 5, 384, 322  # tiles in the front crop's shape
HEADLINE_H = 84
HEADLINES = {"teleop": "Trained on teleop", "sim": "Trained on simulations", "cotrain": "Trained on teleop and simulations"}
OUTCOMES_S = 3.0  # every tile shows its outcome for this long at the end
TOUCHED = (255, 255, 255)  # stands out against the yellow wall
DROPPED = (150, 235, 160)  # light green: picked up, so closer to placed than a miss
COLOURS = {"success": GREEN, "touched_not_picked_up": TOUCHED, "dropped_before_ramp": DROPPED}
SHORT = {"success": "placed", "touched_not_picked_up": "touched", "not_picked_up": "missed",
         "held_not_released": "held", "below_tape": "below tape", "off_ramp": "off ramp",
         "dropped_before_ramp": "dropped", "stopped_unsafe": "stopped"}


def tries(folder: Path, speed: int, height: int, seconds: float):
    """The first `seconds` of each try from the front camera, at `speed` times real speed, scaled to `height`."""
    results, episodes = load_run(folder)
    touch = folder / "touch_times.json"  # optional: {"touched_at": {"position": seconds}, "placed_at": {...}, "dropped_at": {...}}, checked by eye
    times = json.loads(touch.read_text()) if touch.exists() else {}
    out = []
    for trial in results["trials"]:
        r = episodes.loc[trial["episode"]]
        key = "observation.images.front"
        video = folder / "dataset/videos" / key / f"chunk-{int(r[f'videos/{key}/chunk_index']):03d}/file-{int(r[f'videos/{key}/file_index']):03d}.mp4"
        start = float(r[f"videos/{key}/from_timestamp"])
        trial = {**trial, **{k: times.get(k, {}).get(str(trial["position"])) for k in ("touched_at", "placed_at", "dropped_at")}}
        out.append((trial, frames(video, start, min(seconds, float(r[f"videos/{key}/to_timestamp"]) - start), speed, height)))
    return results, out


def grid(clips, t: int, cols: int, tile_w: int, tile_h: int, show_outcome: bool, speed: int = 4) -> Image.Image:
    """show_outcome: every tile's outcome. Otherwise touched, placed and dropped appear from the moment they happen."""
    rows = -(-len(clips) // cols)
    image = Image.new("RGB", (cols * tile_w, rows * tile_h), BG)
    draw = ImageDraw.Draw(image)
    for i, (trial, f) in enumerate(clips):
        x, y = (i % cols) * tile_w, (i // cols) * tile_h
        frame = f[min(t, len(f) - 1)]
        image.paste(Image.fromarray(frame).resize((tile_w - 6, tile_h - 6)), (x + 3, y + 3))
        seconds = t * speed / FPS
        event = None
        for key, outcome in (("touched_at", "touched_not_picked_up"), ("placed_at", "success"),
                             ("dropped_at", "dropped_before_ramp")):
            if trial.get(key) is not None and seconds >= trial[key]:
                event = outcome
        still_to_come = trial.get("dropped_at") is not None and seconds < trial["dropped_at"]
        outcome = trial["outcome"] if show_outcome and not still_to_come else event
        if outcome:
            colour = COLOURS.get(outcome, RED)
            draw.rectangle((x + 3, y + 3, x + tile_w - 4, y + tile_h - 4), outline=colour, width=7)
            label = SHORT.get(outcome, outcome)
            f2 = font(26, True)
            tw = draw.textlength(label, font=f2)
            draw.rectangle((x + tile_w - tw - 34, y + 10, x + tile_w - 10, y + 46), fill=colour)
            draw.text((x + tile_w - tw - 22, y + 13), label, font=f2, fill=BG if colour in (TOUCHED, DROPPED) else WHITE)
        draw.rectangle((x + 10, y + 10, x + 52, y + 46), fill=(0, 0, 0))
        draw.text((x + 31, y + 28), str(trial["position"]), font=font(26, True), fill=WHITE, anchor="mm")
    return image


class Writer:
    def __init__(self, path: Path, size: tuple[int, int]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                                      "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                                      "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def add(self, image: Image.Image, seconds: float = 1 / FPS) -> None:
        data = np.asarray(image.convert("RGB")).tobytes()
        for _ in range(max(1, round(seconds * FPS))):
            self.proc.stdin.write(data)

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()
        print(f"Wrote {self.path}", flush=True)


def one_run(clips, speed: int, out: Path, headline: str) -> None:
    width, height = COLS * TILE_W, -(-len(clips) // COLS) * TILE_H
    page = Image.new("RGB", (width, HEADLINE_H + height), BG)
    ImageDraw.Draw(page).text((width / 2, HEADLINE_H / 2), headline, font=font(48, True), fill=WHITE, anchor="mm")
    length = max(len(f) for _, f in clips)
    w = Writer(out, page.size)
    for t in range(length):
        page.paste(grid(clips, t, COLS, TILE_W, TILE_H, t >= length - OUTCOMES_S * FPS, speed), (0, HEADLINE_H))
        w.add(page)
    w.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--speed", type=int, default=1)
    parser.add_argument("--length", type=float, default=25.0, help="Length of the video in seconds")
    parser.add_argument("--join", metavar="NAME", help="One grid of all the runs' tries, saved as NAME_grid.mp4")
    args = parser.parse_args()
    if args.join:
        parts = [tries(folder, args.speed, TILE_H, args.length * args.speed) for folder in args.runs]
        clips = [clip for _, part in parts for clip in part]
        clips.sort(key=lambda clip: clip[0]["position"])
        one_run(clips, args.speed, Path("outputs/videos") / f"{args.join}_grid.mp4", HEADLINES[parts[0][0]["model"]])
        return
    for folder in args.runs:
        results, clips = tries(folder, args.speed, TILE_H, args.length * args.speed)
        one_run(clips, args.speed, Path("outputs/videos") / f"{folder.name}_grid.mp4", HEADLINES[results["model"]])


if __name__ == "__main__":
    main()
