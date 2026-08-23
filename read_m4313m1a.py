"""Continuously read and decode an SRI M4313M1A force/torque sensor."""

import argparse
from datetime import datetime
import sys
import threading
import time

import serial


FRAME_HEADER = b"\xAA\x55"
FRAME_SIZE = 12


def crc8(data):
    """Return the CRC-8 used by the sensor (polynomial 0x8C, LSB first)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x8C if crc & 1 else 0)
    return crc


def decode_sign_magnitude(value, width):
    """Decode the manual's high-bit-sign integer representation."""
    sign_bit = 1 << (width - 1)
    magnitude = value & (sign_bit - 1)
    return -magnitude if value & sign_bit else magnitude


def decode_frame(frame):
    """Decode one validated 12-byte frame into six engineering-unit values."""
    if len(frame) != FRAME_SIZE:
        raise ValueError(f"expected {FRAME_SIZE} bytes, received {len(frame)}")
    if frame[:2] != FRAME_HEADER:
        raise ValueError("invalid frame header")
    if crc8(frame[2:11]) != frame[11]:
        raise ValueError("CRC check failed")

    packed = int.from_bytes(frame[2:11], byteorder="big")
    fields = (
        (packed >> 58) & 0x3FFF,
        (packed >> 44) & 0x3FFF,
        (packed >> 30) & 0x3FFF,
        (packed >> 20) & 0x03FF,
        (packed >> 10) & 0x03FF,
        packed & 0x03FF,
    )
    widths = (14, 14, 14, 10, 10, 10)
    return tuple(
        decode_sign_magnitude(value, width) / 10.0
        for value, width in zip(fields, widths)
    )


class FrameParser:
    """Recover valid sensor frames from arbitrary chunks of serial data."""

    def __init__(self):
        self.buffer = bytearray()
        self.crc_errors = 0

    def feed(self, data):
        self.buffer.extend(data)
        frames = []

        while True:
            header_index = self.buffer.find(FRAME_HEADER)
            if header_index < 0:
                # Keep a trailing 0xAA in case the next chunk starts with 0x55.
                self.buffer[:] = self.buffer[-1:] if self.buffer[-1:] == b"\xAA" else b""
                break
            if header_index:
                del self.buffer[:header_index]
            if len(self.buffer) < FRAME_SIZE:
                break

            candidate = bytes(self.buffer[:FRAME_SIZE])
            if crc8(candidate[2:11]) != candidate[11]:
                self.crc_errors += 1
                del self.buffer[0]
                continue

            del self.buffer[:FRAME_SIZE]
            frames.append(candidate)

        return frames


class M4313M1AReader:
    """Continuously retain the latest valid six-axis sensor measurement."""

    COLUMNS = (
        "force_fx_n",
        "force_fy_n",
        "force_fz_n",
        "torque_mx_nm",
        "torque_my_nm",
        "torque_mz_nm",
    )

    def __init__(
        self, port, baudrate, stop_event, stale_after=0.5, serial_factory=None
    ):
        self.port = port
        self.baudrate = baudrate
        self.stop_event = stop_event
        self.stale_after = stale_after
        self.serial_factory = serial_factory or serial.Serial
        self.connection = None
        self.thread = None
        self.parser = FrameParser()
        self.latest_values = None
        self.latest_at = None
        self.state_lock = threading.Lock()

    def start(self):
        self.connection = self.serial_factory(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_EVEN,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.1,
        )
        self.connection.reset_input_buffer()
        self.thread = threading.Thread(
            target=self._run, name="m4313m1a-reader", daemon=True
        )
        self.thread.start()
        print(
            f"[Check] M4313M1A force/torque sensor ready on {self.port} "
            f"({self.baudrate} baud, 8E1)."
        )

    def _run(self):
        try:
            while not self.stop_event.is_set():
                chunk = self.connection.read(self.connection.in_waiting or FRAME_SIZE)
                received_at = time.monotonic()
                for frame in self.parser.feed(chunk):
                    values = decode_frame(frame)
                    with self.state_lock:
                        self.latest_values = values
                        self.latest_at = received_at
        except (OSError, serial.SerialException) as exc:
            if not self.stop_event.is_set():
                print(f"[M4313M1A] Serial failure: {exc}", file=sys.stderr)
                self.stop_event.set()

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.state_lock:
            if (
                self.latest_values is None
                or self.latest_at is None
                or now - self.latest_at > self.stale_after
            ):
                return None
            return list(self.latest_values)

    def stop(self):
        if self.thread is not None:
            self.thread.join(timeout=0.5)
        if self.connection is not None:
            try:
                self.connection.close()
            except (OSError, serial.SerialException):
                pass
            self.connection = None
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=0.5)
        self.thread = None
        if self.parser.crc_errors:
            print(
                f"[M4313M1A] Ignored {self.parser.crc_errors} frame(s) with "
                "invalid CRC."
            )
        print("[M4313M1A] Closed.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Continuously print M4313M1A force/torque data as CSV."
    )
    parser.add_argument("--port", default="COM4", help="serial port (default: COM4)")
    parser.add_argument(
        "--baudrate", type=int, default=230400, help="baud rate (default: 230400)"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="stop after this many valid frames; 0 runs forever (default: 0)",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="append the complete frame as hexadecimal",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check briefly for incoming serial data, then exit",
    )
    parser.add_argument(
        "--check-seconds",
        type=float,
        default=3.0,
        help="duration of --check in seconds (default: 3.0)",
    )
    return parser.parse_args()


def check_serial_data(port="COM4", baudrate=230400, duration=3.0):
    """Print a short receive report and return True if any bytes arrive."""
    if duration <= 0:
        raise ValueError("duration must be greater than zero")

    parser = FrameParser()
    byte_count = 0
    frame_count = 0
    preview = bytearray()
    last_values = None
    deadline = time.monotonic() + duration

    print(f"Checking {port} for {duration:g} seconds ({baudrate} baud, 8E1)...")
    with serial.Serial(
        port=port,
        baudrate=baudrate,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_EVEN,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.1,
    ) as connection:
        connection.reset_input_buffer()
        while time.monotonic() < deadline:
            chunk = connection.read(connection.in_waiting or FRAME_SIZE)
            if not chunk:
                continue

            byte_count += len(chunk)
            if len(preview) < 64:
                preview.extend(chunk[: 64 - len(preview)])
            for frame in parser.feed(chunk):
                frame_count += 1
                last_values = decode_frame(frame)

    if byte_count == 0:
        print(f"No serial data received from {port}.")
        return False

    print(f"Received {byte_count} byte(s); {frame_count} valid sensor frame(s).")
    if last_values is not None:
        labels = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
        print("Latest data: " + ", ".join(
            f"{label}={value:.1f}" for label, value in zip(labels, last_values)
        ))
    else:
        print("Raw preview: " + preview.hex(" ").upper())
        print("Bytes arrived, but none matched the M4313M1A frame and CRC format.")
    return True


def run(args):
    parser = FrameParser()
    received = 0
    last_data_at = time.monotonic()
    last_notice_at = last_data_at

    with serial.Serial(
        port=args.port,
        baudrate=args.baudrate,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_EVEN,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.2,
    ) as connection:
        columns = "timestamp,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm"
        print(columns + (",raw_hex" if args.raw else ""), flush=True)

        while args.count == 0 or received < args.count:
            chunk = connection.read(connection.in_waiting or FRAME_SIZE)
            now = time.monotonic()
            if chunk:
                last_data_at = now
            elif now - last_data_at >= 5.0 and now - last_notice_at >= 5.0:
                print(
                    f"Waiting for data on {args.port} "
                    f"({args.baudrate} baud, 8E1)...",
                    file=sys.stderr,
                    flush=True,
                )
                last_notice_at = now

            for frame in parser.feed(chunk):
                values = decode_frame(frame)
                timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                line = timestamp + "," + ",".join(f"{value:.1f}" for value in values)
                if args.raw:
                    line += "," + frame.hex(" ").upper()
                print(line, flush=True)
                received += 1
                if args.count and received >= args.count:
                    break

    return received, parser.crc_errors


def main():
    args = parse_args()
    try:
        if args.check:
            return 0 if check_serial_data(
                port=args.port,
                baudrate=args.baudrate,
                duration=args.check_seconds,
            ) else 1
        received, crc_errors = run(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 0
    except serial.SerialException as exc:
        print(f"Serial error on {args.port}: {exc}", file=sys.stderr)
        return 1

    if crc_errors:
        print(f"Ignored {crc_errors} frame(s) with invalid CRC.", file=sys.stderr)
    return 0 if received else 1


if __name__ == "__main__":
    raise SystemExit(main())
