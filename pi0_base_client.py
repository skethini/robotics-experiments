"""Drive the SO-101 from the cloud Pi0 server.

Run this in Terminal.app. The camera and serial port are not available to the
Cursor process. Each request returns a short open-loop chunk. Joint steps are
capped on the follower so one bad prediction cannot swing a motor across its range.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.error
import urllib.request

import cv2
import torch

from lerobot.cameras.configs import Cv2Rotation
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
TASK = "Pick up the Vaseline and place it on the book"


def _token() -> str:
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        raise SystemExit("No Hugging Face token. Run `hf auth login` in this terminal.")
    return token


def _post(url: str, token: str, image_b64: str, state: list[float]) -> list[list[float]]:
    body = json.dumps({"image_jpeg_b64": image_b64, "state": state, "task": TASK}).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/act",
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise SystemExit(f"Server returned {exc.code}: {detail}") from exc
    if "actions" not in payload:
        raise SystemExit(f"Unexpected server response: {payload}")
    return payload["actions"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--fps", type=float, default=30)
    args = parser.parse_args()

    token = _token()
    robot = SO101Follower(
        SO101FollowerConfig(
            port="/dev/tty.usbmodemFOLLOWER",
            id="my_follower_arm",
            max_relative_target=15.0,
            cameras={
                "front": OpenCVCameraConfig(
                    index_or_path=0,
                    fps=30,
                    width=1280,
                    height=720,
                    rotation=Cv2Rotation.ROTATE_180,
                )
            },
        )
    )
    print("Connecting to the follower. Power must be on.", flush=True)
    robot.connect()
    print("Connected. Put the Vaseline and book in frame, then press Enter to start.", flush=True)
    print("Ctrl-C stops the arm.", flush=True)
    try:
        input()
        deadline = time.perf_counter() + args.duration
        while time.perf_counter() < deadline:
            observation = robot.get_observation()
            frame = observation["front"]
            if isinstance(frame, torch.Tensor):
                frame = frame.detach().cpu().numpy()
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                raise SystemExit("Could not encode the camera frame.")
            state = [float(observation[name]) for name in JOINTS]
            print("Asking Pi0 for the next motion...", flush=True)
            actions = _post(args.url, token, base64.b64encode(encoded.tobytes()).decode(), state)
            period = 1.0 / args.fps
            for action in actions:
                if time.perf_counter() >= deadline:
                    break
                robot.send_action({name: float(value) for name, value in zip(JOINTS, action, strict=True)})
                time.sleep(period)
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
