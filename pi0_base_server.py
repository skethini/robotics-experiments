"""Serve the fine-tuned Pi0 over HTTP for one SO-101 camera and six joints.

The checkpoint's own cameras are base/left-wrist/right-wrist and its action
width is 32. This process maps the single front image onto the base camera,
lets the model mask the two missing views, and turns the first six action
dimensions back into joint units with the Vaseline dataset's mean and std.
Actions are clamped to the range seen in those demonstrations.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors

# Override with PI0_MODEL_ID / PI0_STATS_DATASET; the stats must come from the dataset the model trained on.
DATASET_REPO = os.environ.get("PI0_STATS_DATASET", "sumedhakethini/so101-vaseline-pi0")
MODEL_ID = os.environ.get("PI0_MODEL_ID", "sumedhakethini/pi0-vaseline-fast")
TASK = "Pick up the Vaseline and place it on the book"
JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
EXECUTE_STEPS = 20
PORT = 8000

_lock = threading.Lock()
_policy = None
_preprocessor = None
_action_mean = None
_action_std = None
_action_min = None
_action_max = None


def _stat_vector(stats: dict, key: str, name: str) -> torch.Tensor:
    value = stats[key][name]
    vector = torch.tensor(value, dtype=torch.float32).flatten()
    if vector.numel() != len(JOINTS):
        raise RuntimeError(f"{key}.{name} has length {vector.numel()}, expected {len(JOINTS)}")
    return vector


def load_model() -> None:
    global _policy, _preprocessor, _action_mean, _action_std, _action_min, _action_max
    stats_path = hf_hub_download(DATASET_REPO, "meta/stats.json", repo_type="dataset")
    stats = json.loads(open(stats_path).read())
    state_action_stats = {
        "observation.state": stats["observation.state"],
        "action": stats["action"],
    }
    _action_mean = _stat_vector(stats, "action", "mean")
    _action_std = _stat_vector(stats, "action", "std")
    _action_min = _stat_vector(stats, "action", "min")
    _action_max = _stat_vector(stats, "action", "max")

    print(f"Loading {MODEL_ID}", flush=True)
    policy = PI0Policy.from_pretrained(MODEL_ID)
    policy.config.device = "cuda"
    policy = policy.to("cuda").eval()
    preprocessor, _postprocessor = make_pi0_pre_post_processors(policy.config, state_action_stats)
    _policy = policy
    _preprocessor = preprocessor
    print("Model ready", flush=True)


def _decode_image(payload: str) -> torch.Tensor:
    raw = base64.b64decode(payload)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def predict(image_b64: str, state: list[float], task: str) -> list[list[float]]:
    if len(state) != len(JOINTS):
        raise ValueError(f"state must have {len(JOINTS)} values")
    image = _decode_image(image_b64)
    observation = {
        "observation.images.base_0_rgb": image,
        "observation.state": torch.tensor(state, dtype=torch.float32),
        "task": task or TASK,
    }
    with _lock, torch.inference_mode():
        batch = _preprocessor(observation)
        chunk = _policy.predict_action_chunk(batch)
    actions = chunk[0, :EXECUTE_STEPS, : len(JOINTS)].float().cpu()
    actions = actions * _action_std + _action_mean
    actions = torch.maximum(torch.minimum(actions, _action_max), _action_min)
    return actions.tolist()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] in ("/", "/health"):
            self._send(200, {"ready": _policy is not None, "model": MODEL_ID, "task": TASK, "joints": list(JOINTS)})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/act":
            self._send(404, {"error": "not found"})
            return
        if _policy is None:
            self._send(503, {"error": "model is still loading"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            request = json.loads(self.rfile.read(length))
            actions = predict(request["image_jpeg_b64"], request["state"], request.get("task", TASK))
        except Exception as exc:  # noqa: BLE001
            self._send(400, {"error": str(exc)})
            return
        self._send(200, {"actions": actions, "joints": list(JOINTS)})

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    load_model()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Listening on {PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
