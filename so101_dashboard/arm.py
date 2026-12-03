"""The only owner of the SO-101 serial connection.

Camera capture stays outside this class so a slow frame cannot block a motor
read or a goal write.
"""

from __future__ import annotations

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from so101_dashboard.limits import JOINTS, limit_step


class SO101Arm:
    def __init__(self, port: str, robot_id: str):
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                # The dashboard steps from the last command. LeRobot's own cap would
                # measure that step against the live encoder and starve a lagging joint.
                max_relative_target=None,
                cameras={},
                # Quitting the dashboard must not drop a raised arm. Emergency stop
                # disables torque explicitly.
                disable_torque_on_disconnect=False,
            )
        )
        self._connected = False
        self._commanded: dict[str, float] | None = None

    def connect(self) -> None:
        # calibrate=False: never launch the interactive calibration routine.
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            self.robot.disconnect()
            raise RuntimeError(
                "The motor calibration does not match "
                f"{self.robot.calibration_fpath}. The dashboard will not rewrite it."
            )
        self._connected = True
        self._commanded = None
        # The arm is wherever the encoders say. That pose becomes the first command.
        self.write(self.read(), sync=True)

    def read(self) -> dict[str, float]:
        present = self.robot.bus.sync_read("Present_Position", num_retry=self.robot.config.num_read_retries)
        return {name: float(present[name]) for name in JOINTS}

    def write(self, goals: dict[str, float], sync: bool = False) -> dict[str, float]:
        """Send a goal. A normal write stays within one step of the last command.

        `sync` places the goal on the given pose in one packet. Connect, enabling
        control, and stop use it to match the command to the encoders.
        """
        requested = {name: float(goals[name]) for name in JOINTS}
        stepped = requested if sync or self._commanded is None else limit_step(self._commanded, requested)
        sent = self.robot.send_action({f"{name}.pos": stepped[name] for name in JOINTS})
        self._commanded = {name: float(sent[f"{name}.pos"]) for name in JOINTS}
        return dict(self._commanded)

    def enable_torque(self) -> None:
        self.robot.bus.enable_torque()

    def disable_torque(self) -> None:
        self.robot.bus.disable_torque()

    def disconnect(self) -> None:
        if self._connected:
            self.robot.disconnect()
            self._connected = False
