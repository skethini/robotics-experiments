"""Does a follower motor heat up while holding still, or only when moving?

Runs three phases and logs every motor's temperature, current and failed reads:
  rest  torque off, nothing moves
  hold  torque on, holding the starting pose
  move  torque on, every joint rocking slowly +-DEG around that pose

Stops and switches torque off if any motor reaches --max-temp, or on Ctrl-C.
"""
import argparse
import collections
import math
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_ports import FOLLOWER_PORT

parser = argparse.ArgumentParser()
parser.add_argument("--minutes", type=float, default=3.0, help="Length of each phase")
parser.add_argument("--amplitude", type=float, default=8.0, help="Movement in the move phase, degrees (max 15)")
parser.add_argument("--max-temp", type=int, default=55, help="Stop if any motor gets this hot, deg C")
parser.add_argument("--skip", nargs="+", default=[], metavar="JOINT", help="Unplugged motors, e.g. --skip gripper")
parser.add_argument("--skip-rest", action="store_true", help="Go straight to the hold and move phases")
parser.add_argument("--skip-hold", action="store_true", help="Do not run the hold phase")
parser.add_argument("--port", default=FOLLOWER_PORT)
args = parser.parse_args()

robot = SO101Follower(SO101FollowerConfig(port=args.port, id="my_follower_arm"))
bus = robot.bus
for name in args.skip:  # forget unplugged motors so the bus neither expects nor reads them
    gid = bus.motors.pop(name).id
    for table in (bus._id_to_model_dict, bus._id_to_name_dict, bus._definitions):
        table.pop(gid, None)
    bus.calibration.pop(name, None)
bus.__dict__.pop("ids", None)  # cached_property
bus.connect()
joints = list(bus.motors)


def read(register, joint):
    """One raw register, or None if the motor did not answer."""
    try:
        return bus.read(register, joint, normalize=False, num_retry=3)
    except Exception:
        return None


def temperatures():
    return {j: read("Present_Temperature", j) for j in joints}


def table(temps):
    return "  ".join(f"{j} {'?' if t is None else t}" for j, t in temps.items())


def phase(name, pose, moving):
    """Run one phase. Returns False if a motor got too hot."""
    print(f"\n--- {name} ({args.minutes:g} min) ---", flush=True)
    start_temps, fails, current = temperatures(), collections.Counter(), collections.defaultdict(list)
    print(f"  start  {table(start_temps)}", flush=True)
    start, next_log, temps = time.perf_counter(), 30.0, dict(start_temps)
    garbled = collections.defaultdict(list)
    amplitude = min(args.amplitude, 15.0)
    while (elapsed := time.perf_counter() - start) < args.minutes * 60:
        if moving:
            swing = amplitude * math.sin(2 * math.pi * elapsed / 4) * min(1.0, elapsed)
            try:
                bus.sync_write("Goal_Position", {j: v + swing for j, v in pose.items()})
            except Exception:
                fails["(write)"] += 1
        for j in joints:  # one at a time, so a failure is pinned to its motor
            value = read("Present_Current", j)
            if value is None:
                fails[j] += 1
            else:
                current[j].append(abs(value))
        new = temperatures()
        for j, t in new.items():
            # A motor cannot warm 10 C between two passes: such a value is a garbled reply.
            if t is None or (temps[j] is not None and abs(t - temps[j]) > 10):
                if t is not None:
                    garbled[j].append(t)
            else:
                temps[j] = t
        hot = [j for j, t in temps.items() if t is not None and t >= args.max_temp]
        if hot:
            print(f"  STOPPING: {hot} reached {args.max_temp} C  {table(temps)}", flush=True)
            return False
        if elapsed >= next_log:
            print(f"  {next_log:4.0f}s  {table(temps)}", flush=True)
            next_log += 30.0
        time.sleep(0.02)
    print(f"  end    {table(temps)}")
    print("  change " + "  ".join(
        f"{j} {temps[j] - start_temps[j]:+d}" for j in joints
        if temps[j] is not None and start_temps[j] is not None))
    print("  mean current (raw) " + "  ".join(f"{j} {sum(v) / len(v):.0f}" for j, v in current.items() if v))
    print("  failed reads " + (str(dict(fails)) if fails else "none"), flush=True)
    print("  garbled temperature replies " + (", ".join(f"{j}: {len(v)} (e.g. {v[0]})" for j, v in garbled.items()) or "none"), flush=True)
    return True


torqued = False
try:
    if not args.skip_rest and not phase("rest: torque off", None, False):
        raise SystemExit
    print("\nNext the arm holds still, then moves. Support is not needed, but keep a hand near the power switch.")
    input("Press Enter to switch torque on (Ctrl-C stops): ")
    pose = bus.sync_read("Present_Position", num_retry=3)
    bus.sync_write("Goal_Position", pose)
    torqued = True
    bus.enable_torque()
    if args.skip_hold or phase("hold: torque on, still", pose, False):
        phase("move: torque on, rocking", pose, True)
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    bus.disconnect(disable_torque=torqued)
