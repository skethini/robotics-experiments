"""The arms' serial ports, kept out of git.

Set SO101_PORT and SO101_LEADER_PORT, or put them in robot_ports.json next to this file:

    {"follower": "/dev/tty.usbmodem...", "leader": "/dev/tty.usbmodem..."}

``lerobot-find-port`` finds them. ``python -m so101_ports follower`` prints one, for shell scripts.
"""

import json
import os
import sys
from pathlib import Path

PORTS_PATH = Path(__file__).resolve().parent / "robot_ports.json"
_saved = json.loads(PORTS_PATH.read_text()) if PORTS_PATH.exists() else {}

FOLLOWER_PORT = os.environ.get("SO101_PORT") or _saved.get("follower", "/dev/tty.usbmodemFOLLOWER")
LEADER_PORT = os.environ.get("SO101_LEADER_PORT") or _saved.get("leader", "/dev/tty.usbmodemLEADER")

if __name__ == "__main__":
    print({"follower": FOLLOWER_PORT, "leader": LEADER_PORT}[sys.argv[1]])
