"""Local dashboard server.

The robot process is the only process that opens the serial port. This process
serves the browser, streams the camera, and forwards commands.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import threading
import time
import uuid
from multiprocessing import Process, Queue
from queue import Empty

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from so101_camera import CROP, crop_front
from so101_dashboard.controller import DashboardController
from so101_dashboard.kinematics import ROBOT_DIR
from so101_ports import FOLLOWER_PORT

LOGGER = logging.getLogger("so101_dashboard")
STATIC_DIR = ROBOT_DIR.parent / "static"
HOST = "127.0.0.1"
PORT = 8765


class ModeRequest(BaseModel):
    mode: str


class CartesianRequest(BaseModel):
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    gripper: str = "keep"


class JointRequest(BaseModel):
    joint: str
    position: float


class SettingsRequest(BaseModel):
    increment_m: float
    speed_deg_s: float
    min_height_m: float
    height_offset_m: float | None = None


def robot_process_main(command_queue: Queue, result_queue: Queue, state_queue: Queue, autoconnect: bool) -> None:
    from so101_dashboard.arm import SO101Arm
    from so101_dashboard.limits import default_calibration_path

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    port = os.environ.get("SO101_PORT", FOLLOWER_PORT)
    robot_id = os.environ.get("SO101_ID", "my_follower_arm")
    controller = DashboardController(SO101Arm(port, robot_id), default_calibration_path(robot_id))
    if autoconnect:
        result = controller.connect()
        logging.info(result.get("error") or result)
    next_tick = time.perf_counter()
    while True:
        commands = []
        try:
            while True:
                commands.append(command_queue.get_nowait())
        except Empty:
            pass
        shutdown = False
        for command in commands:
            if command.get("op") == "shutdown":
                controller.disconnect()
                shutdown = True
                break
            result_queue.put({"id": command.get("id"), **_dispatch(controller, command)})
        if shutdown:
            _publish(state_queue, controller.snapshot())
            return
        controller.tick()
        _publish(state_queue, controller.snapshot())
        next_tick += 0.1
        delay = next_tick - time.perf_counter()
        if delay < 0:
            next_tick = time.perf_counter()
        else:
            time.sleep(delay)


def _dispatch(controller: DashboardController, command: dict) -> dict:
    operation = command.get("op")
    if operation == "connect":
        return controller.connect()
    if operation == "reconnect":
        return controller.reconnect()
    if operation == "disconnect":
        return controller.disconnect()
    if operation == "estop":
        return controller.estop()
    if operation == "stop":
        return controller.stop_motion()
    if operation == "mode":
        return controller.set_mode(str(command.get("mode", "")))
    if operation == "cartesian":
        return controller.cartesian(
            float(command.get("dx", 0.0)),
            float(command.get("dy", 0.0)),
            float(command.get("dz", 0.0)),
            str(command.get("gripper", "keep")),
        )
    if operation == "joint":
        return controller.joint(str(command.get("joint", "")), float(command.get("position", 0.0)))
    if operation == "zero":
        return controller.set_model_zero()
    if operation == "settings":
        return controller.update_settings(
            float(command["increment_m"]),
            float(command["speed_deg_s"]),
            float(command["min_height_m"]),
            None if command.get("height_offset_m") is None else float(command["height_offset_m"]),
        )
    return {"ok": False, "error": "Unknown command."}


def _publish(state_queue: Queue, snapshot: dict) -> None:
    try:
        while True:
            state_queue.get_nowait()
    except Empty:
        pass
    state_queue.put(snapshot)


class DashboardHub:
    def __init__(self) -> None:
        self.commands: Queue = Queue()
        self.results: Queue = Queue()
        self.states: Queue = Queue(maxsize=1)
        self.lock = threading.Lock()
        self.call_lock = threading.Lock()
        self.state: dict = {"connected": False, "message": "Starting.", "joints": {}, "mode": "monitor"}
        self.jpeg: str | None = None
        self.camera: dict = {"connected": False, "fps": 0.0, "latency_ms": None, "seq": 0}

    def call(self, operation: str, timeout: float = 8.0, **payload) -> dict:
        request_id = str(uuid.uuid4())
        with self.call_lock:
            self.commands.put({"id": request_id, "op": operation, **payload})
            deadline = time.perf_counter() + timeout
            while time.perf_counter() < deadline:
                try:
                    message = self.results.get(timeout=0.05)
                except Empty:
                    continue
                if message.get("id") == request_id:
                    return message
            return {"ok": False, "error": "The robot process did not answer."}


def create_app(hub: DashboardHub) -> FastAPI:
    app = FastAPI(title="SO-101 teleoperation")

    @app.get("/api/state")
    def state() -> dict:
        with hub.lock:
            return hub.state

    @app.post("/api/connect")
    def connect() -> dict:
        return hub.call("connect")

    @app.post("/api/reconnect")
    def reconnect() -> dict:
        return hub.call("reconnect")

    @app.post("/api/disconnect")
    def disconnect() -> dict:
        return hub.call("disconnect")

    @app.post("/api/estop")
    def estop() -> dict:
        return hub.call("estop")

    @app.post("/api/stop")
    def stop() -> dict:
        return hub.call("stop")

    @app.post("/api/mode")
    def mode(request: ModeRequest) -> dict:
        return hub.call("mode", mode=request.mode)

    @app.post("/api/cartesian")
    def cartesian(request: CartesianRequest) -> dict:
        return hub.call("cartesian", dx=request.dx, dy=request.dy, dz=request.dz, gripper=request.gripper)

    @app.post("/api/joint")
    def joint(request: JointRequest) -> dict:
        return hub.call("joint", joint=request.joint, position=request.position)

    @app.post("/api/zero")
    def zero() -> dict:
        return hub.call("zero")

    @app.post("/api/settings")
    def settings(request: SettingsRequest) -> dict:
        return hub.call(
            "settings",
            increment_m=request.increment_m,
            speed_deg_s=request.speed_deg_s,
            min_height_m=request.min_height_m,
            height_offset_m=request.height_offset_m,
        )

    @app.websocket("/ws")
    async def websocket_endpoint(socket: WebSocket) -> None:
        await socket.accept()
        last_camera = None
        try:
            while True:
                with hub.lock:
                    current_state = dict(hub.state)
                    jpeg = hub.jpeg
                    camera = dict(hub.camera)
                await socket.send_json({"type": "state", **current_state})
                if jpeg is not None and camera.get("seq") != last_camera:
                    last_camera = camera.get("seq")
                    await socket.send_json({"type": "camera", "jpeg_b64": jpeg, **camera})
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            return

    app.mount("/robot", StaticFiles(directory=ROBOT_DIR), name="robot")
    index = STATIC_DIR / "index.html"
    if index.is_file():

        @app.get("/")
        def root() -> FileResponse:
            return FileResponse(index)

    assets = STATIC_DIR / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")
    return app


def _state_loop(hub: DashboardHub, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            snapshot = hub.states.get(timeout=0.2)
        except Empty:
            continue
        with hub.lock:
            hub.state = snapshot


def _camera_loop(hub: DashboardHub, stop: threading.Event) -> None:
    capture = cv2.VideoCapture(CROP["front_index"])
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CROP["capture_width"])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CROP["capture_height"])
    if not capture.isOpened():
        with hub.lock:
            hub.camera = {
                "connected": False,
                "fps": 0.0,
                "latency_ms": None,
                "seq": 0,
                "error": f"Camera index {CROP['front_index']} did not open.",
            }
        return
    window_start = time.perf_counter()
    frames = 0
    fps = 0.0
    sequence = 0
    while not stop.is_set():
        started = time.perf_counter()
        ok, frame = capture.read()
        error = None if ok and frame is not None else "The camera stopped returning frames."
        if error is None:
            try:
                frame = crop_front(frame)
            except ValueError as exc:
                error = str(exc)
        if error is not None:
            with hub.lock:
                hub.camera = {
                    "connected": False,
                    "fps": 0.0,
                    "latency_ms": None,
                    "seq": sequence,
                    "error": error,
                }
            time.sleep(0.2)
            continue
        encoded, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not encoded:
            continue
        latency_ms = (time.perf_counter() - started) * 1000.0
        frames += 1
        elapsed = time.perf_counter() - window_start
        if elapsed >= 1.0:
            fps = frames / elapsed
            frames = 0
            window_start = time.perf_counter()
        sequence += 1
        with hub.lock:
            hub.jpeg = base64.b64encode(buffer.tobytes()).decode("ascii")
            hub.camera = {
                "connected": True,
                "fps": round(fps, 1),
                "latency_ms": round(latency_ms, 1),
                "width": CROP["width"],
                "height": CROP["height"],
                "seq": sequence,
                "error": None,
            }
        time.sleep(0.05)
    capture.release()


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    autoconnect = os.environ.get("SO101_AUTOCONNECT", "1") != "0"
    hub = DashboardHub()
    process = Process(
        target=robot_process_main,
        args=(hub.commands, hub.results, hub.states, autoconnect),
        daemon=True,
    )
    process.start()
    stop = threading.Event()
    threading.Thread(target=_state_loop, args=(hub, stop), daemon=True).start()
    threading.Thread(target=_camera_loop, args=(hub, stop), daemon=True).start()
    try:
        uvicorn.run(create_app(hub), host=HOST, port=PORT, log_level="info")
    finally:
        stop.set()
        hub.commands.put({"op": "shutdown"})
        process.join(timeout=3)
        if process.is_alive():
            process.terminate()
