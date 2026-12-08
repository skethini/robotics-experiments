"""Compare what the rollout camera sees with a training frame, side by side and blended.

Grabs one frame exactly as lerobot-rollout does (same index, size and 180-degree rotation),
puts it next to the first frame of a main-camera training episode, and opens the result.
If the live view is upside down, mirrored, from another camera, or framed differently,
it shows here. Run from Terminal.app, which has camera permission:

    python -m so101_sim.camera_check            # camera index 0, compared with episode 20
    python -m so101_sim.camera_check --index 1
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from so101_sim import extract

OUT = Path("outputs/camera_check.png")


def live_frame(index: int) -> np.ndarray:
    """One BGR frame through LeRobot's own camera class, as the rollout reads it."""
    from lerobot.cameras.configs import Cv2Rotation
    from lerobot.cameras.opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

    camera = OpenCVCamera(OpenCVCameraConfig(index_or_path=index, fps=30, width=1280, height=720,
                                             rotation=Cv2Rotation.ROTATE_180))
    camera.connect()
    try:
        time.sleep(1.0)  # let exposure settle
        frame = None
        for _ in range(10):
            frame = camera.read()
        # LeRobot returns RGB; OpenCV writes BGR.
        return cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
    finally:
        camera.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, default=0, help="Camera index, as in --robot.cameras")
    parser.add_argument("--episode", type=int, default=20, help="Training episode to compare with (8-47 share the main camera)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    root, episodes, _ = extract.load_dataset(extract.DATASET, True)
    train = extract.read_frame(root, episodes, args.episode, 0)
    live = live_frame(args.index)
    if live.shape != train.shape:
        print(f"Size differs: live {live.shape[1]}x{live.shape[0]}, training {train.shape[1]}x{train.shape[0]}")
        live = cv2.resize(live, (train.shape[1], train.shape[0]))

    blend = cv2.addWeighted(live, 0.5, train, 0.5, 0)
    tiles = [cv2.resize(img, (640, 360)) for img in (live, train, blend)]
    for tile, label in zip(tiles, ("live (as rollout sees it)", f"training episode {args.episode}", "50/50 blend")):
        cv2.putText(tile, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(tile, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.hstack(tiles))
    print(f"Wrote {args.out}")
    subprocess.run(["open", str(args.out)], check=False)


if __name__ == "__main__":
    main()
