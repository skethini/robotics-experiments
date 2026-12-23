"""Closed-loop SO-101 control with Claude Fable 5.2.

Fable sees one camera frame and the current joint positions, then returns a
short trajectory of joint waypoints. The arm plays that chunk, then Fable
looks again. Each waypoint is clipped to 15 degrees from the previous one
and to the joint range recorded in the Vaseline demonstrations.

Run from Terminal.app. The camera and the serial port are not available to
the Cursor process.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time

import cv2
import torch

from lerobot.cameras.configs import Cv2Rotation
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_ports import FOLLOWER_PORT

MODEL = "claude-fable-5-2"
TASK = "Pick up the pink Vaseline tub and place it on the blue book"
JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
# Range of the recorded demonstrations. Gripper near 0 is closed; near 40 is open.
LIMITS = {
    "shoulder_pan.pos": (-49.5, 12.4),
    "shoulder_lift.pos": (-56.9, 67.1),
    "elbow_flex.pos": (-70.4, 71.6),
    "wrist_flex.pos": (49.8, 102.6),
    "wrist_roll.pos": (-179.0, 179.1),
    "gripper.pos": (0.1, 40.2),
}
STEP_LIMIT = 15.0
CHUNK = 3


def _client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Create a key at https://platform.claude.com/settings/keys "
            "and run: export ANTHROPIC_API_KEY=sk-ant-..."
        )
    import anthropic

    return anthropic.Anthropic()


def _frame_jpeg(frame) -> str:
    if isinstance(frame, torch.Tensor):
        frame = frame.detach().cpu().numpy()
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise SystemExit("Could not encode the camera frame.")
    return base64.standard_b64encode(encoded.tobytes()).decode()


def _prompt(state: dict[str, float], chunk: int, phone: bool) -> str:
    joint_lines = []
    for name in JOINTS:
        low, high = LIMITS[name]
        if name == "gripper.pos":
            note = f" (allowed {low:.1f} to {high:.1f}; 0 = closed, 40 = open)"
        else:
            note = f" (allowed {low:.1f} to {high:.1f})"
        joint_lines.append(f"- {name}: {state[name]:.2f}{note}")
    keys = ", ".join(JOINTS)
    views = (
        "- An overhead camera image, already rotated upright.\n"
        "- A phone camera image of the same table from another angle. Use both views.\n"
        if phone
        else "- An overhead camera image, already rotated upright.\n"
    )
    return (
        f"Task: {TASK}.\n\n"
        "You receive:\n\n"
        + views
        + "- The current measured joint positions.\n"
        "- The allowed joint ranges.\n\n"
        "Your goal is to move the robot toward completing the task safely and reliably.\n\n"
        "Planning instructions:\n\n"
        "1. Identify the Vaseline, blue book, gripper, and robot arm in the image.\n"
        "2. Infer the next useful movement based on the current visual scene and joint positions.\n"
        f"3. Plan the next {chunk} waypoints of a continuous motion. "
        "Do not attempt to plan the entire task if it requires more waypoints.\n"
        "4. Prefer approaching the tub from above, grasping it, lifting it clear of the table, "
        "moving above the book, lowering it, and releasing it in that order.\n"
        "5. Do not assume the grasp succeeded without visual confirmation.\n"
        "6. Avoid collisions with the table, book, and other objects.\n"
        "7. If uncertain about the object's position or a safe movement, "
        "prioritize a small corrective movement over a large speculative one.\n\n"
        "Joint constraints:\n\n"
        "Current measured joint positions (degrees):\n\n"
        + "\n".join(joint_lines)
        + "\n\nEach waypoint must:\n\n"
        "- Specify absolute target joint positions in degrees.\n"
        f"- Change each joint by no more than {STEP_LIMIT:.0f} degrees from the previous position.\n"
        "- Remain within its allowed range.\n\n"
        "Output:\n\n"
        f"Return a JSON array containing exactly {chunk} objects, one per waypoint. "
        "Each object must contain exactly these keys:\n"
        f"{keys}.\n\n"
        "No prose, explanations, or Markdown."
    )


def _clip_chain(raw_steps: list[dict], state: dict[str, float]) -> list[dict[str, float]]:
    previous = dict(state)
    clipped = []
    for raw in raw_steps:
        target = {}
        for name in JOINTS:
            low, high = LIMITS[name]
            value = min(high, max(low, float(raw[name])))
            delta = min(STEP_LIMIT, max(-STEP_LIMIT, value - previous[name]))
            target[name] = previous[name] + delta
        clipped.append(target)
        previous = target
    return clipped


def _parse_chunk(text: str, state: dict[str, float], chunk: int) -> list[dict[str, float]]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match is None:
        one = re.search(r"\{.*\}", text, re.DOTALL)
        if one is None:
            raise ValueError(f"no JSON trajectory in the reply: {text!r}")
        data = [json.loads(one.group(0))]
    else:
        data = json.loads(match.group(0))
    if isinstance(data, dict) and "waypoints" in data:
        data = data["waypoints"]
    if not isinstance(data, list) or not data:
        raise ValueError(f"trajectory must be a non-empty list: {data!r}")
    steps = []
    for item in data[:chunk]:
        if not isinstance(item, dict):
            raise ValueError(f"waypoint is not an object: {item!r}")
        missing = [name for name in JOINTS if name not in item]
        if missing:
            raise ValueError(f"waypoint is missing {missing}: {item}")
        steps.append(item)
    return _clip_chain(steps, state)


def _reply_text(message) -> str:
    parts = [block.text for block in message.content if getattr(block, "type", None) == "text"]
    if not parts:
        raise ValueError(f"model returned no text: {message.content}")
    return "\n".join(parts)


def ask_fable(
    client,
    images: list[tuple[str, str]],
    state: dict[str, float],
    effort: str,
    chunk: int,
) -> list[dict[str, float]]:
    content: list[dict] = []
    for label, image_b64 in images:
        content.append({"type": "text", "text": label})
        content.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64},
            }
        )
    content.append({"type": "text", "text": _prompt(state, chunk, phone=len(images) > 1)})
    message = client.messages.create(
        model=MODEL,
        max_tokens=6000,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": content}],
    )
    text = _reply_text(message)
    print(text, flush=True)
    return _parse_chunk(text, state, chunk)


class PhoneCamera:
    """A second view from an iPhone Continuity Camera index or an HTTP video URL."""

    def __init__(self, index: int | None, url: str | None) -> None:
        if index is not None and url:
            raise SystemExit("Pass either --phone-index or --phone-url, not both.")
        self._capture = None
        if index is None and not url:
            return
        source: int | str = url if url else index
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            raise SystemExit(
                f"Could not open the phone camera ({source}). "
                "For an iPhone, turn on Continuity Camera and find its index with the camera list command. "
                "For an Android phone, pass the app's video URL with --phone-url."
            )
        self._capture = capture
        print(f"Phone camera open: {source}", flush=True)

    @property
    def enabled(self) -> bool:
        return self._capture is not None

    def jpeg(self) -> str:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError("Phone camera returned no frame.")
        # OpenCV yields BGR. The overhead camera is converted from RGB in _frame_jpeg.
        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        encoded_ok, encoded = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not encoded_ok:
            raise RuntimeError("Could not encode the phone frame.")
        return base64.standard_b64encode(encoded.tobytes()).decode()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10, help="How many camera looks to take")
    parser.add_argument("--chunk", type=int, default=CHUNK, help="Waypoints to execute after each look")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--phone-index", type=int, default=None, help="OpenCV index of a Continuity Camera iPhone")
    parser.add_argument("--phone-url", default=None, help="HTTP video URL from a phone webcam app")
    args = parser.parse_args()

    client = _client()
    robot = SO101Follower(
        SO101FollowerConfig(
            port=FOLLOWER_PORT,
            id="my_follower_arm",
            max_relative_target=STEP_LIMIT,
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
    phone = PhoneCamera(args.phone_index, args.phone_url)
    print("Connecting to the follower. The 12V supply must be on.", flush=True)
    robot.connect()
    print("Connected. Set the Vaseline and the book, then press Enter.", flush=True)
    print(
        f"Ctrl-C stops the arm. Each look returns {args.chunk} waypoints, "
        "capped at 15 degrees from the one before it.",
        flush=True,
    )
    try:
        input()
        for step in range(1, args.steps + 1):
            observation = robot.get_observation()
            state = {name: float(observation[name]) for name in JOINTS}
            images = [("Overhead camera.", _frame_jpeg(observation["front"]))]
            if phone.enabled:
                images.append(("Phone camera.", phone.jpeg()))
            print(f"\nLook {step}/{args.steps}. Asking Fable for {args.chunk} waypoints...", flush=True)
            started = time.perf_counter()
            try:
                trajectory = ask_fable(client, images, state, args.effort, args.chunk)
            except Exception as exc:
                print(f"Skipped this look: {exc}", flush=True)
                continue
            print(
                f"Reply in {time.perf_counter() - started:.1f}s. Playing {len(trajectory)} waypoints.",
                flush=True,
            )
            for index, target in enumerate(trajectory, start=1):
                print(f"  waypoint {index}/{len(trajectory)}: {target}", flush=True)
                robot.send_action(target)
                time.sleep(0.45)
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        phone.close()
        robot.disconnect()


if __name__ == "__main__":
    main()
