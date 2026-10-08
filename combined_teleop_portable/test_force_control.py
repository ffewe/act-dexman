"""Interactive hardware test for the hand's native force-control mode."""

import argparse
import sys
import time

import connect2


AXES = ("thumb rotation", "thumb bend", "index", "middle", "ring", "pinky")
TACTILE_FINGERS = ("thumb bend", "index", "middle", "ring", "pinky")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Configure and run one hand's native force-control grasp."
    )
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument(
        "--port",
        help="serial port (default: selected side's port from connect2.py)",
    )
    parser.add_argument("--baud", type=int, default=connect2.BAUD_RATE)
    parser.add_argument(
        "--duration",
        type=float,
        metavar="SECONDS",
        help="automatically stop after this duration instead of waiting for Enter",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print parameters and the 0x40 frame without opening the serial port",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="skip confirmations; requires --duration",
    )
    args = parser.parse_args(argv)
    if args.baud <= 0:
        parser.error("--baud must be greater than zero")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be greater than zero")
    if args.yes and args.duration is None:
        parser.error("--yes requires --duration so force control stops automatically")
    if args.port is None:
        args.port = (
            connect2.RIGHT_HAND_PORT if args.side == "right" else connect2.LEFT_HAND_PORT
        )
    return args


def show_configuration(side, port, baud, config, frame):
    print(f"Hand: {side.upper()}  Port: {port}  Baud: {baud}")
    print("Six-axis order: " + ", ".join(AXES))
    print(f"  enables:       {tuple(config['enables'])}")
    print(f"  speeds:        {tuple(config['speeds'])}")
    print(f"  initial angles:{tuple(config['initial_angles'])}")
    print(f"  maximum angles:{tuple(config['maximum_angles'])}")
    print("Threshold order: " + ", ".join(TACTILE_FINGERS))
    print(f"  thresholds:    {tuple(config['thresholds'])}")
    print("0x40 frame: " + frame.hex(" ").upper())


def confirm(prompt, expected):
    try:
        return input(prompt).strip() == expected
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return False


def run_test(args):
    is_right = args.side == "right"
    config = connect2.get_force_control_config(is_right)
    controller = connect2.SerialHandController(
        args.port, is_right=is_right, baudrate=args.baud
    )
    try:
        frame = controller.build_force_control_parameters_frame()
    except ValueError as exc:
        print(f"Invalid {args.side} force-control configuration: {exc}", file=sys.stderr)
        return 2

    show_configuration(args.side, args.port, args.baud, config, frame)
    if args.dry_run:
        return 0

    print("Stop all other hand-control programs before continuing.")
    print("Keep fingers clear; enabled axes will move from initial to maximum angles.")
    if not args.yes and not confirm("Type CONFIGURE to send parameters: ", "CONFIGURE"):
        print("Test cancelled; no serial command sent.")
        return 2

    if not controller.connect():
        print(f"Failed to open {args.side} hand on {args.port}.", file=sys.stderr)
        return 1

    started = False
    result = 0
    try:
        print("[Test] Sending force parameters (0x40)...")
        if not controller.configure_force_control():
            print("[Test] Hand rejected 0x40 or no valid acknowledgement arrived.", file=sys.stderr)
            return 1
        print("[Test] Parameters accepted.")

        if not args.yes and not confirm(
            "Type START to begin the force-controlled grasp: ", "START"
        ):
            print("[Test] Start cancelled.")
            return 2

        print("[Test] Starting force control (0x4A/01)...")
        if not controller.start_force_control():
            print("[Test] Hand rejected 0x4A/01 or no valid acknowledgement arrived.", file=sys.stderr)
            return 1
        started = True
        print("[Test] FORCE CONTROL ACTIVE.")

        if args.duration is None:
            try:
                input("Press Enter to stop and return all axes to zero... ")
            except EOFError:
                print("[Test] Input closed; stopping.")
        else:
            print(f"[Test] Automatically stopping after {args.duration:.2f} seconds.")
            time.sleep(args.duration)
    except KeyboardInterrupt:
        print("\n[Test] Interrupted; stopping force control.")
        result = 130
    finally:
        if started:
            print("[Test] Exiting force control (0x4A/00); hand should return to zero.")
            if not controller.stop_force_control():
                print("[Test] WARNING: no successful stop acknowledgement.", file=sys.stderr)
                result = 1
        controller.close()
        print("[Test] Serial port closed.")
    return result


def main(argv=None):
    return run_test(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
