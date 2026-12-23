"""Does a follower motor turn towards its goal, or away from it?

Only the tested joint gets torque, limited to a fraction of its strength. It is asked to turn
5 degrees one way, then 5 degrees the other. If it turns away from the goal, torque is cut at once.

    python check_joint_direction.py              # wrist_roll
    python check_joint_direction.py wrist_flex   # compare with a healthy joint

The motor's hidden turn count is cleared first (see motor_turns.py), so a joint that was turned by
hand past +-180 degrees passes. One that still turns away has a fault of its own.

Lay the arm down so it rests without being held, with the gripper free to turn.
"""
import argparse
import time
from so101_ports import FOLLOWER_PORT

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
STEP_DEG = 5.0
AWAY_DEG = 2.0


def nudge(bus, joint: str, step: float, seconds: float = 1.5) -> tuple[str, float]:
    """Ask for one small turn. Returns the verdict and how far it turned towards the goal (negative = away)."""
    def position() -> float:
        return float(bus.sync_read("Present_Position", [joint], num_retry=3)[joint])

    start = position()
    bus.sync_write("Goal_Position", {joint: start})
    bus.enable_torque([joint])
    moved = 0.0
    try:
        bus.sync_write("Goal_Position", {joint: start + step})
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            change = (position() - start + 180) % 360 - 180
            moved = change if step > 0 else -change
            if moved < -AWAY_DEG:
                return "AWAY", moved
    finally:
        bus.disable_torque([joint])
    return ("towards" if moved > abs(step) * 0.4 else "barely moved"), moved


def wait_for_middle(bus, joint: str, within: float = 60.0, hold: float = 1.0) -> None:
    """Show the live angle until the joint has been turned by hand to within ``within`` degrees of 0."""
    since = None
    while True:
        angle = float(bus.sync_read("Present_Position", [joint], num_retry=3)[joint])
        if abs(angle) > within:
            since = None
            print(f"\r{joint} is at {angle:+4.0f} degrees. Turn it gently by hand towards 0 ...   ", end="", flush=True)
        else:
            since = since or time.perf_counter()
            if time.perf_counter() - since >= hold:
                print(f"\r{joint} is at {angle:+4.0f} degrees. Good, let go.{' ' * 30}", flush=True)
                return
        time.sleep(0.05)


def main() -> None:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    from motor_turns import clear_turn_counts

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("joint", nargs="?", default="wrist_roll", choices=JOINTS)
    parser.add_argument("--torque", type=int, default=300, help="Out of 1000")
    parser.add_argument("--port", default=FOLLOWER_PORT)
    args = parser.parse_args()
    bus = SO101Follower(SO101FollowerConfig(port=args.port, id="my_follower_arm")).bus
    bus.connect()
    try:
        bus.disable_torque()
        if args.joint == "wrist_roll":
            wait_for_middle(bus, args.joint)
        input(f"Lay the arm down with the gripper free to turn. Enter turns {args.joint} by {STEP_DEG:.0f} degrees and back: ")
        clear_turn_counts(bus, [args.joint])
        full = bus.read("Torque_Limit", args.joint, normalize=False)
        bus.write("Torque_Limit", args.joint, args.torque, normalize=False)
        try:
            verdicts = []
            for step in (STEP_DEG, -STEP_DEG):
                verdict, moved = nudge(bus, args.joint, step)
                verdicts.append(verdict)
                print(f"  asked for {step:+.0f} degrees: {verdict} ({moved:+.1f} degrees towards the goal)", flush=True)
                if verdict == "AWAY":
                    break
                time.sleep(0.3)
        finally:
            bus.write("Torque_Limit", args.joint, int(full), normalize=False)
        if "AWAY" in verdicts:
            print(f"\nFAULT: {args.joint} turns away from its goal. Do not run the arm with this motor powered.")
        elif all(v == "towards" for v in verdicts):
            print(f"\nOK: {args.joint} follows its goal both ways.")
        else:
            print(f"\nUnclear: {args.joint} hardly moved. Check it is free to turn, or try --torque 500.")
    finally:
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
