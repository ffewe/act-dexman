#!/usr/bin/env python3
"""Exit stale right-hand native force mode and switch to position commands.

This is a recovery utility, not the ACT deployment loop. It never sends the
native-force parameter frame (0x40) and never starts force control (0x4A/1).
It only requests force-mode exit (0x4A/0), observes 0x4B status, and then sends
the fixed position command used for the writing task.
"""
from __future__ import annotations

import argparse
import time

import serial


HEADER = 0x5A
TAIL = 0x5D
POSITION_CMD = 0x10
POSITION_LEN = 0x11
FORCE_CONTROL_CMD = 0x4A
FORCE_STATUS_CMD = 0x4B
REPLY_LEN = 0x07
STATUS_REPLY_LEN = 0x0D
ANGLE_CMD = 0xF1
ANGLE_QUERY_LEN = 0x07

# Exact right-hand pose used by connect2.py for /Volume/diana_writing.
DEFAULT_ANGLES = (75, 25, 25, 25, 25, 25)


def checksum(frame: bytes | list[int]) -> int:
    return sum(frame[1:-2]) & 0xFF


def finish(frame: list[int]) -> bytes:
    frame[-2] = checksum(frame)
    return bytes(frame)


def read_exactly(ser: serial.Serial, size: int) -> bytes:
    data = bytearray()
    deadline = time.monotonic() + max(0.2, float(ser.timeout or 0.05) * 6.0)
    while len(data) < size and time.monotonic() < deadline:
        chunk = ser.read(size - len(data))
        if chunk:
            data.extend(chunk)
    return bytes(data)


def read_reply(ser: serial.Serial, command: int, expected_size: int) -> bytes | None:
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if read_exactly(ser, 1) != bytes([HEADER]):
            continue
        head = read_exactly(ser, 2)
        if len(head) != 2:
            continue
        received_command, size = head
        if size < 5 or size > 255:
            continue
        rest = read_exactly(ser, size - 3)
        if len(rest) != size - 3:
            continue
        frame = bytes([HEADER, received_command, size]) + rest
        if (
            received_command == command
            and size == expected_size
            and frame[-1] == TAIL
            and frame[-2] == checksum(frame)
        ):
            return frame
    return None


def read_angles(ser: serial.Serial) -> list[int] | None:
    frame = finish([HEADER, ANGLE_CMD, ANGLE_QUERY_LEN, 0, 0, 0, TAIL])
    ser.reset_input_buffer()
    ser.write(frame)
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if read_exactly(ser, 1) != bytes([HEADER]):
            continue
        head = read_exactly(ser, 2)
        if len(head) != 2:
            continue
        command, size = head
        if command != ANGLE_CMD or size not in (0x0B, 0x0C):
            if size >= 5:
                read_exactly(ser, size - 3)
            continue
        rest = read_exactly(ser, size - 3)
        if len(rest) != size - 3:
            continue
        reply = bytes([HEADER, command, size]) + rest
        if reply[-1] == TAIL and reply[-2] == checksum(reply):
            return list(reply[4:10])
    return None

def stop_force_control(ser: serial.Serial) -> bool:
    frame = finish([HEADER, FORCE_CONTROL_CMD, 0x07, 0, 0, 0, TAIL])
    ser.reset_input_buffer()
    ser.write(frame)
    reply = read_reply(ser, FORCE_CONTROL_CMD, REPLY_LEN)
    return reply is not None and reply[3] == 1 and reply[4] == 0


def query_status(ser: serial.Serial) -> list[int] | None:
    frame = finish([HEADER, FORCE_STATUS_CMD, 0x07, 0, 0, 0, TAIL])
    ser.reset_input_buffer()
    ser.write(frame)
    reply = read_reply(ser, FORCE_STATUS_CMD, STATUS_REPLY_LEN)
    return list(reply[5:11]) if reply is not None else None


def send_position(ser: serial.Serial, angles: tuple[int, ...]) -> None:
    frame = [HEADER, POSITION_CMD, POSITION_LEN, 0x01]
    for angle in angles:
        frame.extend([int(angle), 0x01])
    frame.extend([0, TAIL])
    ser.write(finish(frame))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Exit stale right-hand force mode and use position-only control"
    )
    parser.add_argument("--port", default="/dev/right_hand")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--position-repeat", type=int, default=3)
    parser.add_argument("--position-interval", type=float, default=0.3)
    parser.add_argument("--angles", type=int, nargs=6, default=DEFAULT_ANGLES)
    args = parser.parse_args()

    angles = tuple(args.angles)
    if any(angle < 0 or angle > 90 for angle in angles):
        parser.error("angles must be in the range 0..90 degrees")

    try:
        with serial.Serial(
            args.port,
            args.baud,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.05,
        ) as ser:
            print(f"[Switch] connected: {args.port}")
            stopped = False
            for attempt in range(1, args.retries + 1):
                stopped = stop_force_control(ser)
                print(f"[Switch] 0x4A/0 attempt {attempt}: {'ACK' if stopped else 'no ACK'}")
                if stopped:
                    break
                time.sleep(0.3)
            if not stopped:
                # Some firmware does not implement/ACK 0x4A. Continue with
                # the position-only command, but report that force mode could
                # not be explicitly switched off.
                print(
                    "[Switch] warning: no 0x4A/0 ACK; continuing with "
                    "position-only recovery"
                )

            before = read_angles(ser)
            print(f"[Switch] angle feedback before position command: {before}")

            deadline = time.monotonic() + args.timeout
            last_status = None
            while time.monotonic() < deadline:
                last_status = query_status(ser)
                print(f"[Switch] 0x4B status: {last_status}")
                if last_status is not None and not any(last_status):
                    print("[Switch] hand reports idle")
                    break
                time.sleep(0.1)
            else:
                print("[Switch] warning: hand did not report all-zero idle status")

            # Position-only recovery. This does not configure or start force mode.
            for index in range(max(1, args.position_repeat)):
                send_position(ser, angles)
                print(f"[Switch] position command {index + 1}: {angles}")
                time.sleep(max(0.0, args.position_interval))

            after = read_angles(ser)
            print(f"[Switch] angle feedback after position command: {after}")
            if after is None:
                print("[Switch] warning: hand did not answer angle feedback")
            print("[Switch] position-only hand command completed")
            return 0
    except Exception as exc:
        print(f"[Switch] failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
