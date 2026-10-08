"""Force-guided Cartesian motion for DIANA arms with an SRI M4313M1A sensor.

The sensor is read through an RS485-to-USB adapter. The controller tares the
stationary sensor, converts its force from the sensor frame to the robot base
frame, and integrates a bounded Cartesian velocity command. TCP orientation is
held at its startup value; sensor torque is decoded for monitoring only.

Examples:
    python force_guided_motion.py --left
    python force_guided_motion.py --right --release-brake
    python force_guided_motion.py --left --right
    python force_guided_motion.py --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Optional

import numpy as np
import serial


SENSOR_BAUD = 230400
SENSOR_HEADER = b"\xAA\x55"
SENSOR_FRAME_SIZE = 12
SENSOR_PAYLOAD_SIZE = 9
SENSOR_RPY = (3.14159, 3.23109e-15, 3.14159)

LEFT_ROBOT_IP = "192.168.11.60"
RIGHT_ROBOT_IP = "192.168.11.61"
LEFT_SENSOR_PORT = "COM6"
RIGHT_SENSOR_PORT = "COM4"

DEFAULT_CONTROL_HZ = 72.0
SERVO_AH_T = 0.04
SERVO_GAIN = 300
SERVO_SCALE = 1.0
SAFETY_CHECK_PERIOD = 0.05
MAX_SERVO_FAILURES = 3
MAX_COMMAND_DT = 0.05
MAX_TCP_FOLLOWING_ERROR = 0.05

_DIANA_API = None
_DLL_DIRECTORY_HANDLE = None


def crc8_sri(data: bytes) -> int:
    """CRC-8 from the M4313M1A manual (reflected polynomial 0x8C)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            low_bit = crc & 1
            crc >>= 1
            if low_bit:
                crc ^= 0x8C
    return crc


def decode_sign_magnitude(value: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    magnitude = value & (sign_bit - 1)
    return -magnitude if value & sign_bit else magnitude


def parse_force_frame(frame: bytes) -> np.ndarray:
    """Return [Fx, Fy, Fz, Mx, My, Mz] in N and Nm."""
    if len(frame) != SENSOR_FRAME_SIZE:
        raise ValueError(f"expected {SENSOR_FRAME_SIZE} bytes, got {len(frame)}")
    if frame[:2] != SENSOR_HEADER:
        raise ValueError("invalid sensor frame header")

    payload = frame[2:11]
    if crc8_sri(payload) != frame[11]:
        raise ValueError("invalid sensor frame CRC")

    packed = int.from_bytes(payload, byteorder="big", signed=False)
    widths = (14, 14, 14, 10, 10, 10)
    remaining = 72
    values = []
    for width in widths:
        remaining -= width
        raw = (packed >> remaining) & ((1 << width) - 1)
        values.append(decode_sign_magnitude(raw, width) / 10.0)
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class SensorSample:
    wrench: np.ndarray
    timestamp: float
    sequence: int


class M4313Reader:
    def __init__(self, port: str, name: str):
        self.port = port
        self.name = name
        self._serial: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[SensorSample] = None
        self._error: Optional[BaseException] = None
        self.valid_frames = 0
        self.crc_errors = 0

    def start(self) -> None:
        self._serial = serial.Serial(
            port=self.port,
            baudrate=SENSOR_BAUD,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_EVEN,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.02,
        )
        self._serial.reset_input_buffer()
        self._thread = threading.Thread(
            target=self._read_loop,
            name=f"m4313-{self.name.lower()}",
            daemon=True,
        )
        self._thread.start()

    def _read_loop(self) -> None:
        buffer = bytearray()
        try:
            while not self._stop_event.is_set():
                assert self._serial is not None
                chunk = self._serial.read(max(1, self._serial.in_waiting))
                if not chunk:
                    continue
                buffer.extend(chunk)

                while True:
                    header_index = buffer.find(SENSOR_HEADER)
                    if header_index < 0:
                        if buffer[-1:] == SENSOR_HEADER[:1]:
                            buffer[:] = buffer[-1:]
                        else:
                            buffer.clear()
                        break
                    if header_index:
                        del buffer[:header_index]
                    if len(buffer) < SENSOR_FRAME_SIZE:
                        break

                    frame = bytes(buffer[:SENSOR_FRAME_SIZE])
                    try:
                        wrench = parse_force_frame(frame)
                    except ValueError:
                        self.crc_errors += 1
                        del buffer[0]
                        continue

                    del buffer[:SENSOR_FRAME_SIZE]
                    now = time.monotonic()
                    with self._lock:
                        self.valid_frames += 1
                        self._latest = SensorSample(
                            wrench=wrench,
                            timestamp=now,
                            sequence=self.valid_frames,
                        )
        except BaseException as exc:
            self._error = exc

    def latest(self) -> Optional[SensorSample]:
        if self._error is not None:
            raise RuntimeError(f"[{self.name}] sensor reader failed") from self._error
        with self._lock:
            if self._latest is None:
                return None
            return SensorSample(
                wrench=self._latest.wrench.copy(),
                timestamp=self._latest.timestamp,
                sequence=self._latest.sequence,
            )

    def wait_for_first_sample(self, timeout: float = 3.0) -> SensorSample:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            sample = self.latest()
            if sample is not None:
                return sample
            time.sleep(0.01)
        raise TimeoutError(
            f"[{self.name}] no valid M4313 frame on {self.port}; expected "
            f"{SENSOR_BAUD} baud, 8-E-1"
        )

    def tare(self, duration: float) -> tuple[np.ndarray, np.ndarray, int]:
        deadline = time.monotonic() + duration
        samples = []
        previous_sequence = -1
        while time.monotonic() < deadline:
            sample = self.latest()
            if sample is not None and sample.sequence != previous_sequence:
                samples.append(sample.wrench)
                previous_sequence = sample.sequence
            time.sleep(0.001)
        if len(samples) < max(20, int(duration * 20)):
            raise RuntimeError(
                f"[{self.name}] only received {len(samples)} valid frames while taring"
            )
        data = np.asarray(samples, dtype=np.float64)
        return data.mean(axis=0), data.std(axis=0), len(samples)

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._serial is not None and self._serial.is_open:
            self._serial.close()


def rotation_matrix_from_rpy(rpy: tuple[float, float, float]) -> np.ndarray:
    """URDF-style fixed-axis RPY: Rz(yaw) * Ry(pitch) * Rx(roll)."""
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotation_matrix_from_axis_angle(rotvec: np.ndarray) -> np.ndarray:
    vector = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = vector / angle
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def clamp_norm(vector: np.ndarray, maximum: float) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= maximum or norm < 1e-12:
        return value.copy()
    return value * (maximum / norm)


def move_towards(current: np.ndarray, target: np.ndarray, max_delta: float) -> np.ndarray:
    delta = np.asarray(target) - np.asarray(current)
    distance = float(np.linalg.norm(delta))
    if distance <= max_delta or distance < 1e-12:
        return np.asarray(target, dtype=np.float64).copy()
    return np.asarray(current, dtype=np.float64) + delta * (max_delta / distance)


def radial_deadband(force: np.ndarray, threshold: float) -> np.ndarray:
    magnitude = float(np.linalg.norm(force))
    if magnitude <= threshold or magnitude < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return force * ((magnitude - threshold) / magnitude)


def load_diana_api():
    global _DIANA_API, _DLL_DIRECTORY_HANDLE
    if _DIANA_API is not None:
        return _DIANA_API

    script_dir = Path(__file__).resolve().parent
    bin_dir = script_dir / "bin"
    if not bin_dir.is_dir():
        raise RuntimeError(f"DIANA SDK directory not found: {bin_dir}")
    sys.path.insert(0, str(bin_dir))
    if hasattr(os, "add_dll_directory"):
        _DLL_DIRECTORY_HANDLE = os.add_dll_directory(str(bin_dir))

    # The SDK loads GenericAlgorithm.dll lazily during initSrv and searches the
    # process working directory despite add_dll_directory. teleop3.py therefore
    # also keeps the working directory at bin for the lifetime of the process.
    os.chdir(bin_dir)
    import DianaApi  # type: ignore
    _DIANA_API = DianaApi
    return _DIANA_API


class DianaArm:
    def __init__(
        self,
        name: str,
        ip: str,
        requested_max_speed: float,
        release_brake: bool,
    ):
        self.name = name
        self.ip = ip
        self.api = load_diana_api()
        self.joint_count = 7
        self.start_pose = np.zeros(6, dtype=np.float64)
        self.command_pose = np.zeros(6, dtype=np.float64)
        self.released_brake = False
        self.servo_failures = 0
        self.last_safety_check = 0.0
        self.closed = False
        self.service_initialized = False

        try:
            print(f"[{self.name}] connecting to robot {self.ip}")
            init_result = self.api.initSrv((self.ip, 0, 0, 0, 0, 0))
            if init_result is False:
                raise RuntimeError(f"[{self.name}] initSrv failed for {self.ip}")
            self.service_initialized = True
            count = self.api.getJointCount(ipAddress=self.ip)
            if count <= 0:
                raise RuntimeError(f"[{self.name}] getJointCount failed")
            self.joint_count = int(count)

            # These caps are deliberately local. Some controller firmware does
            # not expose the newer generic limit-query methods in DianaApi 2.16.
            self.max_speed = requested_max_speed

            if release_brake:
                if self.api.releaseBrake(self.ip) is False:
                    raise RuntimeError(f"[{self.name}] releaseBrake failed")
                self.released_brake = True

            pose = [0.0] * 6
            if not self.api.getTcpPos(pose, ipAddress=self.ip):
                raise RuntimeError(f"[{self.name}] getTcpPos failed")
            self.start_pose = np.asarray(pose, dtype=np.float64)
            self.command_pose = self.start_pose.copy()
            print(
                f"[{self.name}] TCP start xyz="
                f"{np.array2string(self.start_pose[:3], precision=5)}; "
                f"speed cap={self.max_speed:.3f} m/s"
            )
        except BaseException:
            self.close()
            raise

    def check_safety(self, now: float) -> None:
        if now - self.last_safety_check < SAFETY_CHECK_PERIOD:
            return
        self.last_safety_check = now

        joints = [0.0] * self.joint_count
        if not self.api.getJointPos(joints, ipAddress=self.ip):
            raise RuntimeError(f"[{self.name}] joint position feedback unavailable")
        positions = np.asarray(joints, dtype=np.float64)
        if not np.all(np.isfinite(positions)):
            raise RuntimeError(f"[{self.name}] invalid joint position feedback")

        tcp = [0.0] * 6
        if not self.api.getTcpPos(tcp, ipAddress=self.ip):
            raise RuntimeError(f"[{self.name}] TCP feedback unavailable")
        position_error = float(
            np.linalg.norm(np.asarray(tcp[:3], dtype=np.float64) - self.command_pose[:3])
        )
        if position_error > MAX_TCP_FOLLOWING_ERROR:
            raise RuntimeError(
                f"[{self.name}] TCP following error {position_error:.3f} m exceeds "
                f"{MAX_TCP_FOLLOWING_ERROR:.3f} m"
            )

    def servo_position(self, position: np.ndarray, period: float) -> None:
        self.command_pose[:3] = position
        result = self.api.servoL_ex(
            self.command_pose.tolist(),
            ipAddress=self.ip,
            t=period,
            ah_t=SERVO_AH_T,
            gain=SERVO_GAIN,
            scale=SERVO_SCALE,
            realiable=False,
        )
        if result is False:
            self.servo_failures += 1
            if self.servo_failures >= MAX_SERVO_FAILURES:
                raise RuntimeError(f"[{self.name}] repeated servoL_ex failures")
        else:
            self.servo_failures = 0

    def stop(self) -> None:
        if not self.service_initialized:
            return
        try:
            self.api.stop(self.ip)
        except Exception as exc:
            print(f"[{self.name}] stop failed: {exc}")

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.stop()
        if self.released_brake:
            try:
                self.api.holdBrake(self.ip)
            except Exception as exc:
                print(f"[{self.name}] holdBrake failed: {exc}")
        if self.service_initialized:
            try:
                self.api.destroySrv(self.ip)
            except Exception as exc:
                print(f"[{self.name}] destroySrv failed: {exc}")
            self.service_initialized = False


@dataclass(frozen=True)
class ControlSettings:
    gain: float
    deadband: float
    max_acceleration: float
    max_displacement: float
    force_limit: float
    filter_cutoff: float
    sensor_timeout: float
    force_sign: tuple[float, float, float]
    control_hz: float


class ForceGuideController:
    def __init__(
        self,
        name: str,
        sensor: M4313Reader,
        arm: DianaArm,
        bias: np.ndarray,
        sensor_rpy: tuple[float, float, float],
        settings: ControlSettings,
    ):
        self.name = name
        self.sensor = sensor
        self.arm = arm
        self.bias = np.asarray(bias, dtype=np.float64)
        self.settings = settings
        self.rotation_end_sensor = rotation_matrix_from_rpy(sensor_rpy)
        self.rotation_base_end = rotation_matrix_from_axis_angle(arm.start_pose[3:6])
        self.position = arm.start_pose[:3].copy()
        self.velocity = np.zeros(3, dtype=np.float64)
        self.filtered_force = np.zeros(3, dtype=np.float64)
        self.last_raw_force = np.zeros(3, dtype=np.float64)
        self.last_base_force = np.zeros(3, dtype=np.float64)

    def step(self, now: float, dt: float) -> None:
        sample = self.sensor.latest()
        if sample is None or now - sample.timestamp > self.settings.sensor_timeout:
            raise RuntimeError(
                f"[{self.name}] force sensor timeout over "
                f"{self.settings.sensor_timeout:.3f} s"
            )

        centered_force = (sample.wrench[:3] - self.bias[:3]) * np.asarray(
            self.settings.force_sign, dtype=np.float64
        )
        self.last_raw_force = centered_force
        force_magnitude = float(np.linalg.norm(centered_force))
        if force_magnitude > self.settings.force_limit:
            raise RuntimeError(
                f"[{self.name}] force {force_magnitude:.1f} N exceeds "
                f"{self.settings.force_limit:.1f} N limit"
            )

        alpha = 1.0 - math.exp(-2.0 * math.pi * self.settings.filter_cutoff * dt)
        self.filtered_force += alpha * (centered_force - self.filtered_force)
        active_sensor_force = radial_deadband(
            self.filtered_force, self.settings.deadband
        )
        force_in_end = self.rotation_end_sensor @ active_sensor_force
        self.last_base_force = self.rotation_base_end @ force_in_end

        desired_velocity = clamp_norm(
            self.last_base_force * self.settings.gain,
            self.arm.max_speed,
        )
        self.velocity = move_towards(
            self.velocity,
            desired_velocity,
            self.settings.max_acceleration * dt,
        )

        candidate = self.position + self.velocity * dt
        displacement = candidate - self.arm.start_pose[:3]
        bounded_displacement = clamp_norm(
            displacement, self.settings.max_displacement
        )
        if not np.allclose(displacement, bounded_displacement, atol=1e-12):
            self.velocity.fill(0.0)
        self.position = self.arm.start_pose[:3] + bounded_displacement

        self.arm.check_safety(now)
        self.arm.servo_position(self.position, 1.0 / self.settings.control_hz)

    def status(self) -> str:
        force = np.array2string(self.last_base_force, precision=2, suppress_small=True)
        displacement_mm = 1000.0 * (self.position - self.arm.start_pose[:3])
        displacement = np.array2string(displacement_mm, precision=1, suppress_small=True)
        return f"{self.name} Fbase={force} N dxyz={displacement} mm"


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be a finite value greater than zero")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Move a DIANA arm in the direction of force measured by M4313M1A."
    )
    parser.add_argument(
        "--left",
        nargs="?",
        const=LEFT_SENSOR_PORT,
        metavar="COM_PORT",
        help=f"enable left arm sensor (default port: {LEFT_SENSOR_PORT})",
    )
    parser.add_argument(
        "--right",
        nargs="?",
        const=RIGHT_SENSOR_PORT,
        metavar="COM_PORT",
        help=f"enable right arm sensor (default port: {RIGHT_SENSOR_PORT})",
    )
    parser.add_argument("--left-ip", default=LEFT_ROBOT_IP)
    parser.add_argument("--right-ip", default=RIGHT_ROBOT_IP)
    parser.add_argument(
        "--sensor-rpy",
        nargs=3,
        type=float,
        default=SENSOR_RPY,
        metavar=("ROLL", "PITCH", "YAW"),
        help="arm-end to sensor fixed-axis RPY in radians",
    )
    parser.add_argument(
        "--gain",
        type=positive_float,
        default=0.003,
        help="admittance gain in (m/s)/N (default: 0.003)",
    )
    parser.add_argument("--deadband", type=positive_float, default=2.0, help="force deadband in N")
    parser.add_argument("--max-speed", type=positive_float, default=0.05, help="translation speed cap in m/s")
    parser.add_argument("--max-accel", type=positive_float, default=0.20, help="translation acceleration cap in m/s^2")
    parser.add_argument("--max-travel", type=positive_float, default=0.20, help="maximum distance from startup TCP in m")
    parser.add_argument("--force-limit", type=positive_float, default=60.0, help="stop threshold in N")
    parser.add_argument("--filter-hz", type=positive_float, default=8.0, help="force low-pass cutoff in Hz")
    parser.add_argument("--sensor-timeout", type=positive_float, default=0.10, help="sensor timeout in seconds")
    parser.add_argument("--tare-seconds", type=positive_float, default=1.5)
    parser.add_argument("--control-hz", type=positive_float, default=DEFAULT_CONTROL_HZ)
    parser.add_argument(
        "--force-sign",
        nargs=3,
        type=float,
        choices=(-1.0, 1.0),
        default=(-1.0, -1.0, 1.0),
        metavar=("SX", "SY", "SZ"),
        help="per-axis sensor force signs (default: -1 -1 1)",
    )
    parser.add_argument(
        "--release-brake",
        action="store_true",
        help="release each selected arm brake; otherwise the arm must already be enabled",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="start motion after tare without the ENTER confirmation",
    )
    parser.add_argument("--self-test", action="store_true", help="test decoding and transforms without hardware")
    return parser


def _encode_sign_magnitude(value: float, width: int) -> int:
    magnitude = int(round(abs(value) * 10.0))
    if magnitude >= (1 << (width - 1)):
        raise ValueError("self-test value exceeds packed field")
    return magnitude | ((1 << (width - 1)) if value < 0.0 else 0)


def run_self_test() -> None:
    expected = np.array([12.3, -45.6, 0.0, -1.2, 5.1, -51.1])
    widths = (14, 14, 14, 10, 10, 10)
    packed = 0
    for value, width in zip(expected, widths):
        packed = (packed << width) | _encode_sign_magnitude(value, width)
    payload = packed.to_bytes(SENSOR_PAYLOAD_SIZE, byteorder="big")
    frame = SENSOR_HEADER + payload + bytes([crc8_sri(payload)])
    decoded = parse_force_frame(frame)
    if not np.allclose(decoded, expected):
        raise AssertionError(f"frame decode mismatch: {decoded} != {expected}")

    rotation = rotation_matrix_from_rpy(SENSOR_RPY)
    expected_rotation = np.diag([-1.0, 1.0, -1.0])
    if not np.allclose(rotation, expected_rotation, atol=3e-6):
        raise AssertionError(f"sensor rotation mismatch:\n{rotation}")
    print("Self-test passed: frame decoding, CRC-8, and sensor RPY transform.")


def run(args: argparse.Namespace) -> None:
    selected = []
    if args.left:
        selected.append(("LEFT", args.left, args.left_ip))
    if args.right:
        selected.append(("RIGHT", args.right, args.right_ip))
    if not selected:
        raise ValueError("select at least one arm with --left COM_PORT or --right COM_PORT")
    if len(selected) == 2 and args.left.upper() == args.right.upper():
        raise ValueError("left and right sensors cannot use the same serial port")

    settings = ControlSettings(
        gain=args.gain,
        deadband=args.deadband,
        max_acceleration=args.max_accel,
        max_displacement=args.max_travel,
        force_limit=args.force_limit,
        filter_cutoff=args.filter_hz,
        sensor_timeout=args.sensor_timeout,
        force_sign=tuple(args.force_sign),
        control_hz=args.control_hz,
    )
    sensors: list[M4313Reader] = []
    arms: list[DianaArm] = []
    controllers: list[ForceGuideController] = []

    try:
        for name, port, _ in selected:
            sensor = M4313Reader(port, name)
            sensors.append(sensor)
            sensor.start()
            sensor.wait_for_first_sample()
            print(f"[{name}] receiving M4313 frames from {port}")

        biases = {}
        for sensor in sensors:
            print(
                f"[{sensor.name}] taring for {args.tare_seconds:.1f} s; "
                "keep the arm still, leave the hand attached, and do not touch it"
            )
            bias, standard_deviation, count = sensor.tare(args.tare_seconds)
            biases[sensor.name] = bias
            print(
                f"[{sensor.name}] tare {count} frames, bias="
                f"{np.array2string(bias, precision=2)}, force std="
                f"{np.array2string(standard_deviation[:3], precision=3)} N"
            )

        for name, _, robot_ip in selected:
            arm = DianaArm(name, robot_ip, args.max_speed, args.release_brake)
            arms.append(arm)
            sensor = next(item for item in sensors if item.name == name)
            controllers.append(
                ForceGuideController(
                    name=name,
                    sensor=sensor,
                    arm=arm,
                    bias=biases[name],
                    sensor_rpy=tuple(args.sensor_rpy),
                    settings=settings,
                )
            )

        print(
            "Motion keeps startup orientation and is bounded by "
            f"{args.max_speed:.3f} m/s, {args.max_accel:.3f} m/s^2, "
            f"{args.max_travel:.3f} m travel, and {args.force_limit:.1f} N."
        )
        if not args.no_prompt:
            input("Press ENTER to enable force-guided motion (Ctrl+C to abort): ")

        period = 1.0 / args.control_hz
        previous = time.monotonic()
        next_tick = previous
        last_status = previous
        while True:
            now = time.monotonic()
            dt = min(max(now - previous, 1e-4), MAX_COMMAND_DT)
            previous = now
            for controller in controllers:
                controller.step(now, dt)

            if now - last_status >= 0.25:
                print(" | ".join(item.status() for item in controllers), end="\r", flush=True)
                last_status = now

            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0.0:
                time.sleep(delay)
            elif -delay > period:
                next_tick = time.monotonic()
    finally:
        print()
        for arm in arms:
            arm.stop()
        for arm in arms:
            arm.close()
        for sensor in sensors:
            sensor.close()
        if sensors:
            print(
                "Stopped. Sensor frames: "
                + ", ".join(
                    f"{item.name} valid={item.valid_frames} crc_errors={item.crc_errors}"
                    for item in sensors
                )
            )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nInterrupted by operator.")
        return 0
    except Exception as exc:
        print(f"\nFAULT: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
