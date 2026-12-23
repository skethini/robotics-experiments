"""Read-only check of the follower's motor connections: no torque, no movement.

Reads every motor's position many times and reports which ones ever fail. Run it with the
follower powered and, while it runs, wiggle the cables and turn the arm by hand.

With --torque it also switches motor torque on and rewrites each motor's present position as
its goal on every cycle, as teleoperation does. The arm holds still (it does not move on its
own), and fails the way teleoperation did if power or a cable drops out under load.
"""
import argparse
import collections
import math
import re
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_ports import FOLLOWER_PORT

parser = argparse.ArgumentParser()
parser.add_argument("--reads", type=int, default=300)
parser.add_argument("--torque", action="store_true", help="Hold the arm with torque on while reading")
parser.add_argument("--sweep", type=float, metavar="DEG", help="Also move each joint slowly +-DEG under torque (try 8)")
parser.add_argument("--no-gripper", action="store_true", help="Test with motor 6 (gripper) unplugged")
parser.add_argument("--skip", nargs="+", default=[], metavar="JOINT", help="Joints whose motors are unplugged, e.g. --skip gripper wrist_roll")
parser.add_argument("--port", default=FOLLOWER_PORT)
args = parser.parse_args()

robot = SO101Follower(SO101FollowerConfig(port=args.port, id="my_follower_arm"))
skipped = set(args.skip) | ({"gripper"} if args.no_gripper else set())
for name in skipped:  # forget unplugged motors so the bus neither expects nor reads them
    gid = robot.bus.motors.pop(name).id
    for table in (robot.bus._id_to_model_dict, robot.bus._id_to_name_dict, robot.bus._definitions):
        table.pop(gid, None)
    robot.bus.calibration.pop(name, None)
robot.bus.__dict__.pop("ids", None)  # cached_property: rebuilt from the remaining motors
robot.bus.connect(handshake=False) if "handshake" in robot.bus.connect.__code__.co_varnames else robot.bus.connect()
failures, last, first = collections.Counter(), {}, {}
try:
    args.torque = args.torque or bool(args.sweep)
    if args.torque:
        held = robot.bus.sync_read("Present_Position", num_retry=3)
        robot.bus.sync_write("Goal_Position", held)
        robot.bus.enable_torque(num_retry=5)
        print("Torque on, holding still. Do not force the arm.", flush=True)
    start = time.perf_counter()
    for i in range(args.reads):
        try:
            last = robot.bus.sync_read("Present_Position", num_retry=0)
            first = first or last
            if args.torque:
                robot.bus.sync_write("Goal_Position", last)
        except Exception as exc:
            match = re.search(r"motor (\d+)", str(exc))
            failures[match.group(1) if match else str(exc)[:60]] += 1
        time.sleep(0.01)
    print(f"{args.reads} reads in {time.perf_counter() - start:.1f}s")
    print("Failed reads by motor:", dict(failures) or "none")
    print("Last positions:", {k: round(v, 1) for k, v in last.items()})
    if args.sweep:
        amplitude = min(args.sweep, 15.0)
        print(f"\nMoving each joint slowly +-{amplitude:.0f} degrees. Keep a hand near the power switch.", flush=True)
        input("Press Enter to start (Ctrl-C stops and switches torque off): ")
        base = robot.bus.sync_read("Present_Position", num_retry=3)
        for joint in [j for j in ("wrist_roll", "wrist_flex", "shoulder_pan", "elbow_flex", "shoulder_lift") if j not in skipped]:
            bad, n = collections.Counter(), 0
            for k in range(400):  # 8 s, one full back-and-forth every 4 s
                target = dict(base)
                target[joint] = base[joint] + amplitude * math.sin(2 * math.pi * k / 200) * min(1.0, k / 50)
                try:
                    robot.bus.sync_read("Present_Position", num_retry=0)
                    robot.bus.sync_write("Goal_Position", target)
                except Exception as exc:
                    match = re.search(r"motor (\d+)", str(exc))
                    bad[match.group(1) if match else str(exc)[:60]] += 1
                n += 1
                time.sleep(0.02)
            robot.bus.sync_write("Goal_Position", base)
            time.sleep(0.5)
            print(f"{joint:14s} failed reads by motor: {dict(bad) or 'none'}", flush=True)
finally:
    robot.bus.disconnect(disable_torque=args.torque or bool(args.sweep))
