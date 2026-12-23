"""Warp the rollout camera's view onto the training camera's view.

The camera was moved after the demos were recorded, so the policy sees a scene framed
differently from anything it trained on. Moving the camera back by hand is fiddly; this
fits a homography from the live view to the main training view instead, using SIFT matches
on the table, mat and book (RANSAC drops the arm and anything that moved). Everything on
the table plane then lands where the policy expects it. The arm stands off that plane, so
it is skewed slightly; the closer the camera is to its old pose, the smaller that error.
Pixels the live camera cannot see are filled from the training background plate.

Fit once per camera placement, from Terminal.app (camera permission):

    python -m so101_sim.camera_warp                     # live camera index 0
    python -m so101_sim.camera_warp --frame some.jpg    # or a saved rollout frame

then pass ``--camera-warp outputs/camera_warp.json`` to pi0_base_client.py. Refit whenever
the camera moves, or pass ``--camera-warp auto`` to have the client refit from its first frame
at the start of every trial.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from so101_sim import extract

OUT = Path("outputs/camera_warp.json")
PLATE = Path(__file__).parent / "assets" / "plate_raw.png"
FIT_EPISODES = (20, 30, 40)


class CameraWarp:
    """Applies a fitted warp to BGR or RGB frames of the fitted size."""

    def __init__(self, path: Path):
        data = json.loads(Path(path).read_text())
        self.H = np.asarray(data["homography"], dtype=np.float64)
        self.size = tuple(data["size"])  # (width, height)
        plate = cv2.imread(str(PLATE))
        self.plate_bgr = cv2.resize(plate, self.size) if plate is not None else None
        valid = cv2.warpPerspective(np.full(self.size[::-1], 255, np.uint8), self.H, self.size,
                                    flags=cv2.INTER_NEAREST)
        self.hole = cv2.erode(valid, np.ones((5, 5), np.uint8)) == 0

    def __call__(self, frame: np.ndarray, rgb: bool = False) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) != self.size:
            raise ValueError(f"Frame is {frame.shape[1]}x{frame.shape[0]}, warp was fitted at {self.size}")
        out = cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR)
        if self.plate_bgr is not None:
            out[self.hole] = (self.plate_bgr[..., ::-1] if rgb else self.plate_bgr)[self.hole]
        return out


def fit(live: np.ndarray, trains: list[np.ndarray]) -> tuple[np.ndarray, int, float, np.ndarray]:
    sift = cv2.SIFT_create(8000)
    gray = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kl, dl = sift.detectAndCompute(gray(live), None)
    best = None
    for train in trains:
        kt, dt = sift.detectAndCompute(gray(train), None)
        pairs = cv2.BFMatcher().knnMatch(dl, dt, k=2)
        good = [a for a, b in pairs if a.distance < 0.7 * b.distance]
        if len(good) < 20:
            continue
        src = np.float32([kl[m.queryIdx].pt for m in good])
        dst = np.float32([kt[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None:
            continue
        inl = mask.ravel() == 1
        err = np.linalg.norm(cv2.perspectiveTransform(src[inl].reshape(-1, 1, 2), H).reshape(-1, 2) - dst[inl], axis=1)
        if best is None or inl.sum() > best[1]:
            best = (H, int(inl.sum()), float(np.median(err)), train)
    if best is None:
        raise SystemExit("Could not match the live view to the training view. Is the mat and book in frame?")
    return best


def training_frames() -> list[np.ndarray]:
    root, episodes, _ = extract.load_dataset(extract.DATASET, True)
    return [extract.read_frame(root, episodes, e, 0) for e in FIT_EPISODES]


def fit_and_save(live: np.ndarray, out: Path, source: str, trains: list[np.ndarray] | None = None) -> tuple[int, float]:
    """Fit the warp for a BGR live frame, write it and its preview next to ``out``."""
    trains = trains or training_frames()
    if live.shape != trains[0].shape:
        raise SystemExit(f"Live frame is {live.shape[1]}x{live.shape[0]}; training is {trains[0].shape[1]}x{trains[0].shape[0]}")
    H, inliers, err, train = fit(live, trains)
    if inliers < 60:
        print(f"Warning: only {inliers} matching points; the warp may be poor.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "homography": H.tolist(), "size": [live.shape[1], live.shape[0]], "inliers": inliers,
        "median_error_px": round(err, 2), "fitted_at": datetime.now().isoformat(timespec="seconds"), "source": source,
    }, indent=1) + "\n")
    warped = CameraWarp(out)(live)
    tiles = [cv2.resize(img, (640, 360)) for img in (live, warped, train, cv2.addWeighted(warped, 0.5, train, 0.5, 0))]
    for tile, label in zip(tiles, ("live", "live, warped", "training", "warped + training blend")):
        cv2.putText(tile, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(tile, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(out.with_suffix(".png")), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    return inliers, err


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, default=0, help="Camera index, as in pi0_base_client.py")
    parser.add_argument("--frame", type=Path, help="Fit from this saved frame instead of the live camera")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    if args.frame:
        live = cv2.imread(str(args.frame))
    else:
        from so101_sim.camera_check import live_frame
        live = live_frame(args.index)
    source = str(args.frame) if args.frame else f"camera index {args.index}"
    inliers, err = fit_and_save(live, args.out, source)
    preview = args.out.with_suffix(".png")
    print(f"Wrote {args.out} ({inliers} matching points, median error {err:.1f} px) and {preview}")
    if not args.frame:
        subprocess.run(["open", str(preview)], check=False)


if __name__ == "__main__":
    main()
