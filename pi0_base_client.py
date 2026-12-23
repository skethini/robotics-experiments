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
from datetime import datetime
from pathlib import Path
import urllib.request

import cv2
import torch

from lerobot.cameras.configs import Cv2Rotation
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_ports import FOLLOWER_PORT

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
TASK = "Pick up the Vaseline and place it on the book"
WRIST_ROLL = JOINTS.index("wrist_roll.pos")


def unwrap_wrist_roll(target: float, current: float) -> float:
    """Pick the equivalent of ``target`` nearest ``current``, so the wrist never turns the long way.

    The demos hold the wrist near -158, close to the +-180 seam: a target of +160 is 42 degrees
    away physically but 311 degrees away for the motor, which cannot cross the seam.
    """
    nearest = current + (target - current + 180.0) % 360.0 - 180.0
    return min(180.0, max(-180.0, nearest))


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
    parser.add_argument("--log-dir", type=Path, default=Path("outputs/real_trials"),
                        help="Each trial saves its frames, states and actions here")
    parser.add_argument("--joint-offsets", type=Path,
                        help="JSON with offset_deg per joint: demo-calibration reading minus current reading")
    parser.add_argument("--camera-warp",
                        help="'auto' refits the warp to the training view from the first frame of this trial; "
                             "or a file from python -m so101_sim.camera_warp")
    args = parser.parse_args()
    offsets = [0.0] * len(JOINTS)
    if args.joint_offsets:
        table = json.loads(args.joint_offsets.read_text())["offset_deg"]
        offsets = [float(table.get(name, 0.0)) for name in JOINTS]
        print("Joint offsets (added to state, subtracted from actions):",
              {name.split(".")[0]: value for name, value in zip(JOINTS, offsets) if value}, flush=True)
    warp = None
    if args.camera_warp and args.camera_warp != "auto":
        from so101_sim.camera_warp import CameraWarp

        warp = CameraWarp(Path(args.camera_warp))
        print(f"Warping the camera view with {args.camera_warp}", flush=True)
    trial_dir = args.log_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    (trial_dir / "frames").mkdir(parents=True, exist_ok=True)
    log = open(trial_dir / "steps.jsonl", "w")
    print(f"Logging this trial to {trial_dir}", flush=True)

    token = _token()
    robot = SO101Follower(
        SO101FollowerConfig(
            port=FOLLOWER_PORT,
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
        if args.camera_warp == "auto":
            from so101_sim.camera_warp import CameraWarp, fit_and_save

            frame = robot.get_observation()["front"]
            if isinstance(frame, torch.Tensor):
                frame = frame.detach().cpu().numpy()
            warp_path = trial_dir / "camera_warp.json"
            inliers, err = fit_and_save(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), warp_path, "first frame of this trial")
            warp = CameraWarp(warp_path)
            print(f"Fitted the camera warp: {inliers} matching points, median error {err:.1f} px "
                  f"(preview {warp_path.with_suffix('.png')})", flush=True)
            if inliers < 60:
                raise SystemExit("Too few matches to trust the warp. Is the mat and book in view?")
        start = time.perf_counter()
        query = 0
        deadline = time.perf_counter() + args.duration
        while time.perf_counter() < deadline:
            observation = robot.get_observation()
            frame = observation["front"]
            if isinstance(frame, torch.Tensor):
                frame = frame.detach().cpu().numpy()
            if warp is not None:
                frame = warp(frame, rgb=True)
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                raise SystemExit("Could not encode the camera frame.")
            state = [float(observation[name]) + offset for name, offset in zip(JOINTS, offsets)]
            (trial_dir / "frames" / f"{query:03d}.jpg").write_bytes(encoded.tobytes())
            print("Asking Pi0 for the next motion...", flush=True)
            asked = time.perf_counter()
            actions = _post(args.url, token, base64.b64encode(encoded.tobytes()).decode(), state)
            latency = time.perf_counter() - asked
            sent = []
            period = 1.0 / args.fps
            current_roll = state[WRIST_ROLL] - offsets[WRIST_ROLL]
            for action in actions:
                if time.perf_counter() >= deadline:
                    break
                action = [value - offset for value, offset in zip(action, offsets)]
                action[WRIST_ROLL] = unwrap_wrist_roll(action[WRIST_ROLL], current_roll)
                current_roll = action[WRIST_ROLL]
                robot.send_action({name: float(value) for name, value in zip(JOINTS, action, strict=True)})
                sent.append(action)
                time.sleep(period)
            log.write(json.dumps({"query": query, "t": round(asked - start, 3), "latency_s": round(latency, 3),
                                  "state": state, "actions": actions, "sent": sent}) + "\n")
            log.flush()
            query += 1
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        log.close()
        robot.disconnect()
        print(f"Saved {trial_dir}", flush=True)


if __name__ == "__main__":
    main()
