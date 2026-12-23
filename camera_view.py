"""Show the live cameras side by side, unrotated, each labelled with its OpenCV index.

Run from Terminal.app (camera permission):

    python camera_view.py        # every camera found at indices 0-4
    python camera_view.py 0 2    # only these
    python camera_view.py --front 0   # if the main camera is index 0 (default: cameras.json)

The main camera is shown cropped, as the policy sees it (so101_camera/cameras.json).
In the window: f switches it to the full frame with the crop box drawn, s saves a snapshot of
each camera to outputs/camera_check/ (the main one cropped), q quits.
Indices can change when a camera is plugged in or removed, so check them before recording.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from so101_camera import CROP, MATCH, crop_front, scene_score, scene_shift

TILE = (640, 360)
OUT = Path("outputs/camera_check")


def tile(frame, label: str) -> np.ndarray:
    """Fit the frame inside a tile without stretching it."""
    canvas = np.zeros((TILE[1], TILE[0], 3), np.uint8)
    if frame is not None:
        h, w = frame.shape[:2]
        scale = min(TILE[0] / w, TILE[1] / h)
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        y, x = (TILE[1] - small.shape[0]) // 2, (TILE[0] - small.shape[1]) // 2
        canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    cv2.putText(canvas, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("indices", type=int, nargs="*", help="Camera indices; default: all of 0-4")
    parser.add_argument("--front", type=int, default=CROP["front_index"], help="Index of the main camera, shown cropped")
    args = parser.parse_args()

    cameras = {}
    for index in args.indices or range(5):
        capture = cv2.VideoCapture(index)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cameras[index] = capture
        else:
            capture.release()
    if not cameras:
        raise SystemExit("No camera opened. Run this from Terminal.app and allow camera access.")
    print(f"Showing cameras {list(cameras)}. In the window: f shows the full main view, s saves snapshots, q quits.", flush=True)

    show_full = False
    try:
        while True:
            frames = {}
            for index, capture in cameras.items():
                ok, frame = capture.read()
                frames[index] = frame if ok else None
            shown, labels = dict(frames), {i: f"index {i}" for i in frames}
            if args.front in labels:
                labels[args.front] += " front"
            if CROP["wrist_index"] in labels and CROP["wrist_index"] != args.front:
                labels[CROP["wrist_index"]] += " wrist"
            for i, f in frames.items():  # which camera is actually looking at the ramp
                if f is not None and f.shape[:2] == (CROP["capture_height"], CROP["capture_width"]):
                    score = scene_score(crop_front(f))
                    labels[i] += f"  [RAMP {score:.2f}]" if score >= MATCH else f"  [not ramp {score:.2f}]"
                    if score >= MATCH:  # nudge the camera until this reads 0, 0
                        labels[i] += " off by {:+.0f}, {:+.0f}".format(*scene_shift(crop_front(f)))
            front = frames.get(args.front)
            if front is not None:
                if front.shape[:2] != (CROP["capture_height"], CROP["capture_width"]):
                    labels[args.front] += f": not cropped, frame is {front.shape[1]}x{front.shape[0]}"
                else:
                    frames[args.front] = crop_front(front)
                    if show_full:
                        x, y = CROP["x"], CROP["y"]
                        shown[args.front] = cv2.rectangle(
                            front.copy(), (x, y), (x + CROP["width"], y + CROP["height"]), (0, 255, 0), 3)
                        labels[args.front] += " (full)"
                    else:
                        shown[args.front] = frames[args.front]
                        labels[args.front] += " (cropped)"
            tiles = [tile(f, labels[i] + ("" if f is not None else ": no picture")) for i, f in shown.items()]
            if len(tiles) > 1 and len(tiles) % 2:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
            cv2.imshow("cameras", np.vstack(rows))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                show_full = not show_full
            if key == ord("s"):
                OUT.mkdir(parents=True, exist_ok=True)
                for index, frame in frames.items():
                    if frame is not None:
                        path = OUT / f"live_{time.strftime('%Y%m%d_%H%M%S')}_cam{index}.jpg"
                        cv2.imwrite(str(path), frame)
                        print("Saved", path, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for capture in cameras.values():
            capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
