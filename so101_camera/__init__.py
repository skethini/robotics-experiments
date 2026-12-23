"""The two SO-101 cameras: "front" (main, cropped to the ramp and arm) and "wrist" (full frame).

Neither is rotated: both are mounted the right way up. Every script for the AirPods task and
later tasks must open its cameras through here; tests/test_so101_camera.py fails on one that
does not. The older Vaseline scripts are exempt.

cameras.json holds both camera indices and the crop box, in pixels of the full 1280x720 frame.
Recording and inference read the same file, so the policy always sees the framing it was
trained on. Do not change the box once demos have been recorded. The indices may need
swapping after a camera is replugged; check with camera_view.command.

Indices also move on their own (the Mac's built-in camera and the iPhone can trade places), so
on connect the front camera checks that it is really looking at the ramp: its picture is compared
with front_reference.png, a median of the 50 demos' first frames. If it is not, the other camera
indices are tried and the one showing the ramp is used, with a printed notice; if none shows it,
connecting fails. The wrist camera refuses to start if it is showing the ramp scene instead.

With a lerobot-* command, run from the repo folder with PYTHONPATH=. and pass

    --robot.discover_packages_path=so101_camera
    --robot.cameras="{front: {type: opencv_front_crop, fps: 30}, wrist: {type: opencv_wrist, fps: 30}}"

In Python, use FrontCropCameraConfig(fps=30) and WristCameraConfig(fps=30).
"""

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from lerobot.cameras.configs import CameraConfig, Cv2Rotation
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

CROP = json.loads((Path(__file__).parent / "cameras.json").read_text())
if not (0 <= CROP["x"] < CROP["x"] + CROP["width"] <= CROP["capture_width"]
        and 0 <= CROP["y"] < CROP["y"] + CROP["height"] <= CROP["capture_height"]):
    raise ValueError(f"The crop box in cameras.json does not fit inside the frame: {CROP}")

logger = logging.getLogger(__name__)

# Real front frames score 0.28 or more, also with the iPhone knocked 30 px off; wrist frames, the
# closest wrong picture, 0.22 or less. Checked on 300 frames of 2026-12-20 and 12-21.
MATCH = 0.25
MOVED_PX = 15  # warn when the view has shifted this far from the demos' framing
_SIZE = (100, 84)
_SLACK = 4  # small-copy pixels the view may have moved each way and still be found: 32 crop pixels
_reference = None


def _features(rgb) -> np.ndarray:
    """Fine detail of a small grey copy, normalised, so brightness and colour cast don't count."""
    grey = cv2.resize(np.asarray(rgb, np.float32).mean(2), _SIZE, interpolation=cv2.INTER_AREA)
    detail = grey - cv2.GaussianBlur(grey, (0, 0), 6)
    detail -= detail.mean()
    return detail / (np.linalg.norm(detail) + 1e-6)


def _ref() -> np.ndarray:
    global _reference
    if _reference is None:
        img = cv2.imread(str(Path(__file__).parent / "front_reference.png"))
        _reference = _features(img[..., ::-1])
    return _reference


def _align(front_rgb) -> tuple[float, float, float]:
    """The best match with the demos' view over small shifts, and that shift in crop pixels."""
    middle = _ref()[_SLACK:-_SLACK, _SLACK:-_SLACK].astype(np.float32)
    scores = cv2.matchTemplate(_features(front_rgb).astype(np.float32), middle, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    return float(score), (x - _SLACK) * CROP["width"] / _SIZE[0], (y - _SLACK) * CROP["height"] / _SIZE[1]


def scene_score(front_rgb) -> float:
    """How much a cropped front frame looks like the ramp scene: about 0.3-0.75 if it is, under 0.25 if not."""
    return _align(front_rgb)[0]


def scene_shift(front_rgb) -> tuple[float, float]:
    """Roughly how far (in crop pixels, right and down) the scene has moved against the demos' framing."""
    return _align(front_rgb)[1:]


def _peek(index: int, backend: int, seconds: float = 3.0):
    """The cropped front view of camera `index`, or None if it gives no full-size picture."""
    cap = cv2.VideoCapture(index, backend)
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CROP["capture_width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CROP["capture_height"])
        best, end = None, time.time() + seconds
        while time.time() < end:  # an iPhone can send dark frames for a moment after opening
            ok, frame = cap.read()
            if ok and frame.shape[:2] == (CROP["capture_height"], CROP["capture_width"]):
                crop = crop_front(frame[..., ::-1])
                if best is None or scene_score(crop) > scene_score(best):
                    best = crop
                if scene_score(best) >= MATCH:
                    break
        return best
    finally:
        cap.release()


def find_front_index(skip=(), backend: int = cv2.CAP_ANY, indices=range(6)) -> dict[int, float]:
    """Score every camera index for looking like the ramp scene."""
    scores = {}
    for i in indices:
        if i in skip:
            continue
        crop = _peek(i, backend)
        if crop is not None:
            scores[i] = round(scene_score(crop), 2)
    return scores


def _best_frame(camera, seconds: float = 2.0):
    """The best-matching processed frame the camera gives within `seconds`."""
    best, best_score, end = None, -1.0, time.time() + seconds
    while time.time() < end:
        frame = camera.async_read(timeout_ms=1000)
        score = scene_score(frame)
        if score > best_score:
            best, best_score = frame, score
        if best_score >= MATCH:
            break
        time.sleep(0.1)
    return best, best_score


def crop_front(frame):
    """Cut the crop box out of a full-size frame."""
    if frame.shape[:2] != (CROP["capture_height"], CROP["capture_width"]):
        raise ValueError(f"Expected a {CROP['capture_width']}x{CROP['capture_height']} frame, "
                         f"got {frame.shape[1]}x{frame.shape[0]}")
    x, y = CROP["x"], CROP["y"]
    return frame[y:y + CROP["height"], x:x + CROP["width"]].copy()


@CameraConfig.register_subclass("opencv_front_crop")
@dataclass(kw_only=True)
class FrontCropCameraConfig(OpenCVCameraConfig):
    """width and height are the cropped size, which is what LeRobot stores in the dataset."""

    index_or_path: int | Path = CROP["front_index"]

    def __post_init__(self) -> None:
        super().__post_init__()
        size = (CROP["width"], CROP["height"])
        if (self.width or size[0], self.height or size[1]) != size:
            raise ValueError(f"Leave width and height out; cameras.json sets them to {size}")
        if self.rotation != Cv2Rotation.NO_ROTATION:
            raise ValueError("The front camera is mounted upright; do not rotate it")
        self.width, self.height = size


class FrontCropCamera(OpenCVCamera):
    def connect(self, warmup: bool = True) -> None:
        super().connect(warmup)
        frame, score = _best_frame(self)
        if score < MATCH:
            first = self.index_or_path
            self.disconnect()
            scores = find_front_index(skip={first}, backend=self.backend)
            found = max(scores, key=scores.get) if scores else None
            if found is None or scores[found] < MATCH:
                raise ConnectionError(
                    f"The front camera (index {first}) is not showing the ramp scene (match {score:.2f}, needs {MATCH}), "
                    f"and no other camera is either (scores by index: {scores}). Is the iPhone on its mount, unlocked "
                    "and connected? Check with camera_view.command.")
            print(f"\n*** Front camera: index {first} is not showing the ramp (match {score:.2f}); index {found} is "
                  f"(match {scores[found]:.2f}), so using index {found}. Set front_index to {found} in "
                  "so101_camera/cameras.json to stop seeing this. ***\n", flush=True)
            self.index_or_path = found
            super().connect(warmup)
            frame, score = _best_frame(self)
            if score < MATCH:
                self.disconnect()
                raise ConnectionError(f"Camera index {found} stopped showing the ramp scene after reconnecting (match {score:.2f}).")
        dx, dy = scene_shift(frame)
        logger.info(f"{self} shows the ramp scene (match {score:.2f}).")
        if max(abs(dx), abs(dy)) > MOVED_PX:
            print(f"*** Front camera: the picture is about {dx:+.0f}, {dy:+.0f} px off the demos' framing. "
                  "If the camera was bumped, put it back before recording or running a model. ***", flush=True)

    def _reset_connection_settings(self) -> None:
        super()._reset_connection_settings()
        self.capture_width, self.capture_height = CROP["capture_width"], CROP["capture_height"]

    def _postprocess_image(self, image):
        return crop_front(super()._postprocess_image(image))


@CameraConfig.register_subclass("opencv_wrist")
@dataclass(kw_only=True)
class WristCameraConfig(OpenCVCameraConfig):
    """The wrist camera's full, unrotated frame."""

    index_or_path: int | Path = CROP["wrist_index"]
    width: int | None = 1280
    height: int | None = 720

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rotation != Cv2Rotation.NO_ROTATION:
            raise ValueError("The wrist camera is mounted upright; do not rotate it")


class WristCamera(OpenCVCamera):
    def connect(self, warmup: bool = True) -> None:
        super().connect(warmup)
        frame = self.async_read(timeout_ms=1000)
        if frame.shape[:2] == (CROP["capture_height"], CROP["capture_width"]) and scene_score(crop_front(frame)) >= MATCH:
            index = self.index_or_path
            self.disconnect()
            raise ConnectionError(f"The wrist camera (index {index}) is showing the ramp scene: it is the front camera. "
                                  "Fix the indices in so101_camera/cameras.json; check with camera_view.command.")
