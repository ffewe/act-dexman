import os
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


current_dir = os.path.dirname(os.path.abspath(__file__))
bin_dir = os.path.join(current_dir, "bin")
sys.path.append(bin_dir)
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(bin_dir)
os.chdir(bin_dir)

import DianaApi


ARM_IPS = {
    "left": "192.168.11.60",
    "right": "192.168.11.61",
}
INITIAL_ARM_JOINTS_PATH = Path(current_dir) / "initial_arm_joints.json"


def save_initial_arm_joints(joints_by_side, path=INITIAL_ARM_JOINTS_PATH):
    """Persist the live arm readings for the next teleoperation run."""
    if any(len(joints_by_side.get(side, ())) != 7 for side in ("left", "right")):
        raise ValueError("both arm readings must contain exactly seven joints")
    payload = {
        "left": [float(value) for value in joints_by_side["left"]],
        "right": [float(value) for value in joints_by_side["right"]],
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_path, path)


def main():
    initialized_ips = []
    joints_by_side = {}
    try:
        # Each API session must be initialized before querying its feedback.
        for arm_name, ip_address in ARM_IPS.items():
            if not DianaApi.initSrv((ip_address, 0, 0, 0, 0, 0)):
                raise RuntimeError(f"Could not initialize the {arm_name} arm at {ip_address}")
            initialized_ips.append(ip_address)

            joint_count = DianaApi.getJointCount(ipAddress=ip_address)
            if joint_count <= 0:
                raise RuntimeError(
                    f"Invalid joint count reported by the {arm_name} arm: {joint_count}"
                )

            joints = [0.0] * joint_count
            if not DianaApi.getJointPos(joints, ipAddress=ip_address):
                raise RuntimeError(f"getJointPos failed for the {arm_name} arm")

            joints_by_side[arm_name] = joints
            print(f"{arm_name.capitalize()} arm ({ip_address}) joints: {joints}")
        save_initial_arm_joints(joints_by_side)
        print(
            f"Saved these readings as the next teleop initial arm pose: "
            f"{INITIAL_ARM_JOINTS_PATH}"
        )
    finally:
        for ip_address in reversed(initialized_ips):
            DianaApi.destroySrv(ip_address)


if __name__ == "__main__":
    main()
