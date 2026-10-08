"""Bounded single-joint DIANA servoJ hardware test.

The test reads the live joint position, moves one joint by a small offset,
returns to the original position, and always stops/holds the arm on exit.
It is intentionally separate from policy deployment.
"""

import argparse
import math
import os
import sys
import time


ARM_IPS = {
    "left": "192.168.11.60",
    "right": "192.168.11.61",
}
JOINT_COUNT = 7


def positive_float(value):
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Move one DIANA joint by a bounded offset and return home."
    )
    parser.add_argument("side", choices=tuple(ARM_IPS))
    parser.add_argument(
        "--joint", type=int, choices=range(JOINT_COUNT), default=0,
        help="joint index to move (0..6; default: 0)",
    )
    parser.add_argument(
        "--delta", type=float, default=0.01,
        help="joint offset in radians (default: 0.01)",
    )
    parser.add_argument("--t", type=positive_float, default=0.05)
    parser.add_argument("--ah-t", type=positive_float, default=0.10)
    parser.add_argument("--gain", type=positive_float, default=300.0)
    parser.add_argument("--hold", type=positive_float, default=0.5)
    parser.add_argument(
        "--yes", action="store_true", help="skip the MOVE confirmation"
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.delta) or args.delta == 0.0:
        parser.error("--delta must be finite and non-zero")
    if not 0.03 <= args.ah_t <= 0.2:
        parser.error("--ah-t must be between 0.03 and 0.2 seconds")
    if not 100.0 <= args.gain <= 2000.0:
        parser.error("--gain must be between 100 and 2000")
    if abs(args.delta) > 0.05:
        parser.error("--delta must be between -0.05 and 0.05 radians")
    return args


def finite_joints(values, name):
    values = list(values)
    if len(values) != JOINT_COUNT or not all(math.isfinite(float(v)) for v in values):
        raise RuntimeError(f"{name} must contain seven finite joint values")
    return [float(v) for v in values]


def import_diana_api():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    bin_dir = os.path.join(current_dir, "bin")
    if bin_dir not in sys.path:
        sys.path.insert(0, bin_dir)
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(bin_dir)
    os.chdir(bin_dir)
    import DianaApi

    return DianaApi


def query_limits(api, ip):
    query = getattr(api, "getJointsPositionRange", None)
    if not callable(query):
        query = getattr(api, "getJointsSoftLimitRange", None)
    if not callable(query):
        raise RuntimeError("DianaApi has no joint-limit query")
    lower = [0.0] * JOINT_COUNT
    upper = [0.0] * JOINT_COUNT
    if query(lower, upper, ipAddress=ip) is False:
        raise RuntimeError("joint-limit query failed")
    lower = finite_joints(lower, "lower limits")
    upper = finite_joints(upper, "upper limits")
    if any(lo >= hi for lo, hi in zip(lower, upper)):
        raise RuntimeError("invalid joint limits")
    return lower, upper


def query_joints(api, ip):
    joints = [0.0] * JOINT_COUNT
    if api.getJointPos(joints, ipAddress=ip) is False:
        raise RuntimeError("getJointPos failed")
    return finite_joints(joints, "joint feedback")


def servo(api, ip, joints, args):
    result = api.servoJ(
        joints,
        t=args.t,
        ah_t=args.ah_t,
        gain=args.gain,
        ipAddress=ip,
    )
    if result is False:
        raise RuntimeError("servoJ rejected the command")


def confirm_move(args, ip, current, target):
    print(f"Arm: {args.side.upper()} ({ip})")
    print(f"Joint: {args.joint}, delta: {args.delta:+.6f} rad")
    print(f"Current: {current}")
    print(f"Target:  {target}")
    print("Only this joint will move, then the arm will return to Current.")
    if args.yes:
        return True
    try:
        return input("Type MOVE to continue: ").strip() == "MOVE"
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return False


def run(args):
    api = import_diana_api()
    ip = ARM_IPS[args.side]
    initialized = False
    brake_released = False
    try:
        if api.initSrv((ip, 0, 0, 0, 0, 0)) is False:
            raise RuntimeError(f"initSrv failed for {ip}")
        initialized = True

        count = int(api.getJointCount(ipAddress=ip))
        if count != JOINT_COUNT:
            raise RuntimeError(f"expected 7 joints, controller reports {count}")

        lower, upper = query_limits(api, ip)
        current = query_joints(api, ip)
        target = list(current)
        target[args.joint] += args.delta
        if not lower[args.joint] <= target[args.joint] <= upper[args.joint]:
            raise RuntimeError("target is outside the controller-reported joint limits")

        if not confirm_move(args, ip, current, target):
            return 2

        if api.releaseBrake(ip) is False:
            raise RuntimeError("releaseBrake failed")
        brake_released = True
        print("Brake released; waiting 2 seconds before servoJ.")
        time.sleep(2.0)

        # Re-read after releasing the brake so the return target is current.
        current = query_joints(api, ip)
        target = list(current)
        target[args.joint] += args.delta
        if not lower[args.joint] <= target[args.joint] <= upper[args.joint]:
            raise RuntimeError("target moved outside the joint limits")

        print("Sending bounded servoJ target.")
        servo(api, ip, target, args)
        time.sleep(args.hold)
        print("Returning to the measured starting position.")
        servo(api, ip, current, args)
        time.sleep(args.hold)
        print("Final joints:", query_joints(api, ip))
        print("servoJ test passed.")
        return 0
    finally:
        if initialized:
            try:
                api.stop(ip)
            finally:
                if brake_released:
                    try:
                        api.holdBrake(ip)
                    except Exception as exc:
                        print(f"holdBrake failed: {exc}", file=sys.stderr)
                api.destroySrv(ip)


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except KeyboardInterrupt:
        print("\nInterrupted; the cleanup path will stop the arm.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
