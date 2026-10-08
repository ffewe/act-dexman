"""Safely bend every non-thumb finger on the left robot hand."""

import argparse
import sys
import time

from connect2 import SerialHandController


DEFAULT_PORT = "/dev/ttyUSB1"
DEFAULT_BAUD = 115200
DEFAULT_ANGLE = 90
DEFAULT_RAMP_SECONDS = 1.0
DEFAULT_HOLD_SECONDS = 2.0
DEFAULT_RATE_HZ = 30.0


def command_angles(finger_angle):
    """Return [thumb_rotate, thumb_bend, index, middle, ring, pinky]."""
    angle = int(finger_angle)
    return [90, angle, angle, angle, angle, angle]


def bounded_float(minimum, maximum):
    def parse(value):
        try:
            parsed = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("must be a number") from exc
        if not minimum <= parsed <= maximum:
            raise argparse.ArgumentTypeError(
                f"must be between {minimum} and {maximum}"
            )
        return parsed

    return parse


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Ramp the left robot hand's index, middle, ring, and pinky fingers "
            "to 90 degrees, hold, then return the complete hand to zero."
        )
    )
    parser.add_argument("--port", default=DEFAULT_PORT, help="left hand serial port")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument(
        "--angle",
        type=bounded_float(0.0, 90.0),
        default=float(DEFAULT_ANGLE),
        metavar="0..90",
    )
    parser.add_argument(
        "--ramp-seconds",
        type=bounded_float(0.0, 30.0),
        default=DEFAULT_RAMP_SECONDS,
    )
    parser.add_argument(
        "--hold-seconds",
        type=bounded_float(0.0, 100),
        default=DEFAULT_HOLD_SECONDS,
    )
    parser.add_argument(
        "--rate-hz",
        type=bounded_float(1.0, 100.0),
        default=DEFAULT_RATE_HZ,
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="skip the interactive CLOSE confirmation",
    )
    args = parser.parse_args(argv)
    if args.baud <= 0:
        parser.error("--baud must be greater than zero")
    return args


def confirm_test(args):
    if args.yes:
        return True
    print(
        "This will command the LEFT index, middle, ring, and pinky fingers to "
        f"{args.angle:.0f} degrees on {args.port}, then reopen the hand."
    )
    print("Stop combined_teleop.py and bare_hand_combined_teleop.py first.")
    try:
        response = input("Type CLOSE to continue: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return False
    return response == "CLOSE"


def send_for(controller, angle, duration, rate_hz):
    period = 1.0 / rate_hz
    deadline = time.monotonic() + duration
    while True:
        now = time.monotonic()
        if now >= deadline:
            break
        controller.send_angles(command_angles(round(angle)))
        time.sleep(min(period, max(0.0, deadline - now)))


def run_test(args):
    controller = SerialHandController(
        args.port,
        is_right=False,
        baudrate=args.baud,
    )
    if not controller.connect():
        print(f"Failed to open left robot hand on {args.port}.", file=sys.stderr)
        return 1

    period = 1.0 / args.rate_hz
    try:
        print("[Test] Opening all actuators before the test.")
        controller.send_zero_position()
        time.sleep(0.25)

        if args.ramp_seconds > 0.0:
            print(
                "[Test] Ramping LEFT index, middle, ring, and pinky from 0 to "
                f"{args.angle:.0f} degrees over {args.ramp_seconds:.2f} seconds."
            )
            start = time.monotonic()
            while True:
                elapsed = time.monotonic() - start
                progress = min(1.0, elapsed / args.ramp_seconds)
                angle = round(args.angle * progress)
                controller.send_angles(command_angles(angle))
                if progress >= 1.0:
                    break
                time.sleep(period)
        else:
            print(
                "[Test] Sending LEFT index, middle, ring, and pinky = "
                f"{args.angle:.0f} degrees."
            )
            controller.send_angles(command_angles(round(args.angle)))

        if args.hold_seconds > 0.0:
            print(f"[Test] Holding for {args.hold_seconds:.2f} seconds.")
            send_for(controller, args.angle, args.hold_seconds, args.rate_hz)

        measured = controller.read_angles()
        if measured is not None:
            print(
                "[Test] Measured [thumb_rotate, thumb_bend, index, middle, "
                f"ring, pinky] = {measured}"
            )
        else:
            print("[Test] No valid measured-angle response was received.")
        return 0
    except KeyboardInterrupt:
        print("\n[Test] Interrupted.")
        return 130
    finally:
        print("[Test] Returning all left-hand actuators to zero.")
        controller.send_zero_position()
        time.sleep(0.1)
        controller.close()


def main(argv=None):
    args = parse_args(argv)
    if not confirm_test(args):
        print("Test cancelled; no serial command sent.")
        return 2
    return run_test(args)


if __name__ == "__main__":
    raise SystemExit(main())
