"""Exit 1 when the left J6 sits where its motor presses its connector (preflight.sh).

Past -9.8 deg (measured on the robot) the left wrist's J6 motor presses its
connector and drops off the CAN bus as soon as torque comes on. The gate keeps
the commands above -8 deg (joint_limits.yaml), but the start move runs before the
gate and a limp wrist can fall far past that (it was found at -38 deg after a
stop). Reads the joint with the motors left as they are (no torque).

    python scripts/lib/check_wrist.py [can1]
"""

import math
import sys

LIMIT_DEG = -8.0


def main() -> int:
    interface = sys.argv[1] if len(sys.argv) > 1 else "can1"
    from openarm_driver.driver import SingleArmDriver

    arm = SingleArmDriver("left_arm", can_interface=interface)  # never started: no torque
    if not arm.openarm.get_arm().get_link_stats(5).ever_responded():
        print(f"left J6 does not answer on {interface}; is the arm powered?")
        return 1
    angle = math.degrees(float(arm.fetch_position(refresh=True)[5]))
    if angle < LIMIT_DEG:
        print(f"left J6 is at {angle:+.0f} deg: turn the left wrist by hand until J6 is above {LIMIT_DEG:+.0f} deg "
              "(past -10 deg its motor presses the connector and drops off when torque comes on)")
        return 1
    print(f"left J6 ok ({angle:+.0f} deg)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
