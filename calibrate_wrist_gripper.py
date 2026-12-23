"""Recalibrate only the follower's wrist_roll and gripper (after a motor swap). Torque stays off.

The other four joints keep their calibration. The old file is backed up first.
"""
import shutil
import time

from lerobot.motors import MotorCalibration
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101_ports import FOLLOWER_PORT

JOINTS = ["wrist_roll", "gripper"]

robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="my_follower_arm"))
bus = robot.bus
backup = robot.calibration_fpath.with_name(f"my_follower_arm.backup-{time.strftime('%Y%m%d-%H%M%S')}.json")
shutil.copy(robot.calibration_fpath, backup)
print("Backed up old calibration to", backup)

bus.connect()
try:
    bus.disable_torque(JOINTS)
    input("\n1. Turn the WRIST to its usual middle position (gripper facing the same way as before\n"
          "   the swap, like the leader's at rest) and half open the GRIPPER. Then press Enter: ")
    offsets = bus.set_half_turn_homings(JOINTS)
    print("\n2. Now close the gripper fully and open it fully, a couple of times. Do not force it.")
    mins, maxes = bus.record_ranges_of_motion(["gripper"])
    new = {
        "wrist_roll": MotorCalibration(5, 0, int(offsets["wrist_roll"]), 0, 4095),
        "gripper": MotorCalibration(6, 0, int(offsets["gripper"]), int(mins["gripper"]), int(maxes["gripper"])),
    }
    bus.write_calibration(new, cache=False)
    robot.calibration.update(new)
    robot._save_calibration()
    print("\nSaved:", new)
finally:
    bus.disconnect(disable_torque=False)
