"""Clear the hidden turn count of the follower's Feetech motors before switching torque on.

An STS3215 counts whole turns, even with torque off, but its reported position does not show them.
Turn a joint by hand past +-180 degrees (the wrist roll can) and the motor believes it is a full
turn from any goal: with torque on it drives off at full speed, seemingly the wrong way.
See https://github.com/huggingface/lerobot/issues/5324. Cutting the motors' power also clears it.
"""


def clear_turn_counts(bus, motors=None) -> None:
    """Zero the turn counts. Torque must be off. Settings and calibration are kept."""
    names = list(motors or bus.motors)
    powered = [name for name in names if bus.read("Torque_Enable", name, normalize=False, num_retry=3)]
    if powered:
        raise RuntimeError(f"Switch torque off before clearing turn counts: {powered}")
    # LeRobot has no wrapper for this yet, so it goes through the rustypot bus underneath.
    failed = bus._connected_bus.reset_turn_count([bus.motors[name].id for name in names], retries=3)
    if failed:
        raise RuntimeError(f"Could not clear the turn count (motor id: error): {failed}. "
                           "Unplug the arm's 12V supply for 10 seconds instead.")
