"""Deploy the visual right-arm ACT checkpoint on the real robot.

Default checkpoint:

    /home/kira/act-dexman/ckpt/right_arm_only_visul_postprocess_data

That directory's ``policy_best.ckpt`` was trained with
``detr/models/detr_vae.py``: 7 right-arm joints, one ``color`` camera, no
force projection.  This runner loads it through ``act_real_policy.py``.
The adapter still requires an observation ``force`` field, so the tensor
passed to ``detr_vae.py`` is always zeros.  ``detr_vae.py`` ignores it.
``--force-log`` still opens the right M4313M1A sensor and writes the
baseline-relative 6-axis reading to CSV.  That file is not a model input.

Chunk size, hidden size, and feedforward size are read from the checkpoint
so they stay aligned with ``query_embed``, ``action_head``, and the
transformer.  ``ACT_CKPT_DIR`` can point at another ``detr_vae.py`` visual
checkpoint; a force-model checkpoint is rejected.

The runtime observation keeps the full 16-value robot layout.  The adapter
normalizes only qpos[0:7], and writes the 7D prediction back into action[0:7].

* qpos:    right arm + right hand, then left arm + left hand (16,)
* force:   zeros (6,) into the model. The CSV records the measured sensor.
* images:  RGB ``color`` image cropped identically to training

Runtime actuation:

* right arm: model output action[0:7]
* left arm: measured startup joint pose
* right hand: fixed closed posture, never the model hand bit
* left hand: untouched startup posture
* both hands: skipped when ``--skip-hands`` is supplied
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import signal
import sys
import struct
import threading
import time
from typing import Any, Mapping

import numpy as np
import serial


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
# Allow a policy adapter at the repository root (for example
# act_real_policy.py) to import policy.py, constants.py, and utils.py
# regardless of the directory from which this deployment script is launched.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SIDES = ("right", "left")
JOINT_COUNT = 7
# The arm/hand drivers still use the 16D robot layout. The checkpoint is
# 7D right-arm and visual-only. POLICY_FORCE_DIM is the zero placeholder
# accepted by act_real_policy.py; the network does not read it.
ACTION_DIM = 16
POLICY_ACTION_DIM = 7
POLICY_FORCE_DIM = 6
HAND_ANGLE_COUNT = 6
TAXEL_COUNT = 80

DEFAULT_RATE_HZ = 30.0
DEFAULT_SERVO_AH_T = 0.04
DEFAULT_SERVO_GAIN = 300.0
DEFAULT_MAX_JOINT_STEP_RAD = 0.12
DEFAULT_FEEDBACK_TIMEOUT = 2.0
DEFAULT_CAMERA_TIMEOUT = 2.0
DEFAULT_CAMERA_SCALE = 1.0
# Trained by imitate_episodes.py against detr/models/detr_vae.py.
DEFAULT_CKPT_DIR = REPO_ROOT / "ckpt" / "right_arm_only_visul_postprocess_data"
DEFAULT_CKPT_NAME = "policy_best.ckpt"
DEFAULT_POLICY_PATH = REPO_ROOT / "act_real_policy.py"
CAMERA_CROP_TOP_FRACTION = 1.0 / 3.0
DEFAULT_RIGHT_ARM_IP = "192.168.20.3"
DEFAULT_LEFT_ARM_IP = "192.168.20.2"
DEFAULT_INITIAL_JOINTS_PATH = SCRIPT_DIR / "initial_arm_joints.json"
DEFAULT_INITIAL_JOINTS = {
    "left": (
        -0.6585809474499342,
        -0.8845315372832315,
        -2.201621901336433,
        2.0513400865727958,
        -2.0432863124493252,
        0.03250140713407568,
        1.265702191849572,
    ),
    "right": (
        2.048727525387707,
        0.7043131269216536,
        -1.008016998068333,
        2.1438583083566645,
        0.07207332013023349,
        -0.16612514828636904,
        -1.166184807796765,
    ),
}
INITIAL_MOVE_VELOCITY = 0.2
INITIAL_MOVE_ACCELERATION = 0.4
INITIAL_POSITION_TOLERANCE = 0.1
INITIAL_MOVE_TIMEOUT = 60.0
INITIAL_STABLE_POLLS = 50
INITIAL_ARM_MODE_SETTLE_SECONDS = 2.0
INITIAL_ARM_MODE_SWITCH_TIMEOUT = 60.0
INITIAL_ARM_MODE_RETRY_COUNT = 5
INITIAL_ARM_MODE_RETRY_PERIOD = 5.0


def _as_numpy(value: Any) -> np.ndarray:
    """Convert NumPy, list, or common tensor outputs without keeping gradients."""
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        value = numpy_method()
    return np.asarray(value)


def _finite_vector(name: str, value: Any, length: int) -> np.ndarray:
    """Return a finite float vector with an exact number of elements."""
    try:
        vector = _as_numpy(value).astype(np.float64, copy=False).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if vector.size != length:
        raise ValueError(f"{name} must contain {length} values, got {vector.size}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} contains NaN or infinity")
    return vector.copy()


def _binary_hand_state(value: Any) -> bool:
    """Normalize a policy hand output to open=True or closed=False."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"open", "opened", "true", "yes", "1"}:
            return True
        if normalized in {"close", "closed", "false", "no", "0"}:
            return False
        raise ValueError(f"unrecognized hand state {value!r}")

    scalar = _as_numpy(value).reshape(-1)
    if scalar.size != 1:
        raise ValueError("hand openness must be a scalar")
    try:
        numeric = float(scalar[0])
    except (TypeError, ValueError) as exc:
        raise ValueError("hand openness must be numeric or open/closed") from exc
    if not math.isfinite(numeric):
        raise ValueError("hand openness contains NaN or infinity")
    return numeric >= 0.5


def parse_action(action: Any) -> dict[str, tuple[np.ndarray, bool]]:
    """Convert supported policy outputs to ``{side: (joints, is_open)}``."""
    if isinstance(action, Mapping):
        if "qpos" in action or "action" in action:
            action = action.get("qpos", action.get("action"))
        elif all(side in action for side in SIDES):
            parsed: dict[str, tuple[np.ndarray, bool]] = {}
            for side in SIDES:
                side_action = action[side]
                if not isinstance(side_action, Mapping):
                    raise ValueError(f"action[{side!r}] must be a mapping")
                joints = side_action.get(
                    "joints", side_action.get("joint_positions", side_action.get("angles"))
                )
                hand = side_action.get(
                    "hand_open", side_action.get("open", side_action.get("openness"))
                )
                if joints is None or hand is None:
                    raise ValueError(
                        f"action[{side!r}] requires joints and hand_open"
                    )
                parsed[side] = (
                    _finite_vector(f"{side}.joints", joints, JOINT_COUNT),
                    _binary_hand_state(hand),
                )
            return parsed
        else:
            flat_keys = {
                "right_joints",
                "right_hand_open",
                "left_joints",
                "left_hand_open",
            }
            if flat_keys.issubset(action):
                return {
                    "right": (
                        _finite_vector(
                            "right_joints", action["right_joints"], JOINT_COUNT
                        ),
                        _binary_hand_state(action["right_hand_open"]),
                    ),
                    "left": (
                        _finite_vector(
                            "left_joints", action["left_joints"], JOINT_COUNT
                        ),
                        _binary_hand_state(action["left_hand_open"]),
                    ),
                }

    flat = _finite_vector("action", action, ACTION_DIM)
    return {
        "right": (flat[0:7].copy(), _binary_hand_state(flat[7])),
        "left": (flat[8:15].copy(), _binary_hand_state(flat[15])),
    }


def _load_module_from_path(path: str) -> Any:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"policy file does not exist: {resolved}")
    module_name = f"act_policy_{resolved.stem}_{abs(hash(resolved))}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load policy module from {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_policy(specification: str) -> Any:
    """Load a policy from ``module[:symbol]`` or ``path.py[:symbol]``."""
    if not specification:
        raise ValueError("--policy is required (module[:symbol] or path.py[:symbol])")

    source = specification
    symbol = ""
    candidate, separator, candidate_symbol = specification.rpartition(":")
    if separator and Path(candidate).suffix.lower() == ".py":
        source, symbol = candidate, candidate_symbol
    elif separator and not Path(specification).exists():
        source, _separator, symbol = specification.partition(":")

    module = (
        _load_module_from_path(source)
        if Path(source).suffix.lower() == ".py"
        else importlib.import_module(source)
    )

    if symbol:
        policy = getattr(module, symbol)
        if isinstance(policy, type):
            policy = policy()
    elif callable(getattr(module, "load_policy", None)):
        policy = module.load_policy()
    elif isinstance(getattr(module, "Policy", None), type):
        policy = module.Policy()
    elif callable(getattr(module, "predict", None)):
        policy = module.predict
    elif callable(getattr(module, "act", None)):
        policy = module.act
    else:
        raise AttributeError(
            "policy module must provide load_policy(), Policy, predict(), or act()"
        )

    if not (
        callable(policy)
        or callable(getattr(policy, "predict", None))
        or callable(getattr(policy, "act", None))
    ):
        raise TypeError("loaded policy must be callable or expose predict()/act()")
    reset = getattr(policy, "reset", None)
    if callable(reset):
        reset()
    return policy


def call_policy(policy: Any, observation: Mapping[str, Any]) -> Any:
    predict = getattr(policy, "predict", None)
    if callable(predict):
        return predict(observation)
    act = getattr(policy, "act", None)
    if callable(act):
        return act(observation)
    return policy(observation)


# The hand controller is intentionally kept here so deployment does not depend
# on the separate teleoperation helper module.
# The hand driver uses different native-force closed postures for the two
# physical hands. The right-hand values match the collection-side connect2
# configuration used for the writing task.
HAND_INITIAL_ANGLES = (75, 15, 15, 15, 15, 15)
HAND_MAXIMUM_ANGLES = (75, 40, 40, 40, 40, 40)
# Exact right-hand native-force values used by connect2.py during collection.
RIGHT_HAND_INITIAL_ANGLES = (75, 25, 25, 25, 25, 25)
RIGHT_HAND_MAXIMUM_ANGLES = (75, 43, 43, 43, 43, 43)
HAND_FORCE_RESET_FALLBACK_DELAY = 2.0
HAND_FORCE_IDLE_TIMEOUT = 10.0
HAND_FORCE_STOP_RETRIES = 5
HAND_FORCE_CONFIG_RETRIES = 3
HAND_ENABLES = (1, 1, 1, 1, 1, 1)
HAND_THRESHOLDS = (150, 150, 150, 150, 150)
HAND_SPEEDS = (200, 200, 200, 200, 200, 200)
_tactile_lock = threading.Lock()
_tactile_aggregate = [0.0] * 10
_tactile_taxels = [0] * 160
_tactile_valid = [False, False]


def _reset_tactile_data() -> None:
    with _tactile_lock:
        _tactile_aggregate[:] = [0.0] * 10
        _tactile_taxels[:] = [0] * 160
        _tactile_valid[:] = [False, False]


def _get_force_control_config(_is_right: bool) -> dict[str, tuple[int, ...]]:
    is_right = bool(_is_right)
    return {
        "initial_angles": RIGHT_HAND_INITIAL_ANGLES if is_right else HAND_INITIAL_ANGLES,
        "maximum_angles": RIGHT_HAND_MAXIMUM_ANGLES if is_right else HAND_MAXIMUM_ANGLES,
        "enables": HAND_ENABLES,
        "thresholds": HAND_THRESHOLDS,
        "speeds": HAND_SPEEDS,
    }


def _update_tactile(is_right: bool, values: list[float], taxels: list[int]) -> None:
    offset = 5 if is_right else 0
    taxel_offset = 80 if is_right else 0
    with _tactile_lock:
        _tactile_aggregate[offset : offset + 5] = values[:5]
        _tactile_taxels[taxel_offset : taxel_offset + 80] = taxels[:80]
        _tactile_valid[1 if is_right else 0] = True


def _get_tactile_aggregate() -> list[float]:
    with _tactile_lock:
        return list(_tactile_aggregate)


def _get_tactile_taxels(is_right: bool) -> list[int]:
    with _tactile_lock:
        offset = 80 if is_right else 0
        return list(_tactile_taxels[offset : offset + 80])


def _has_tactile_data(is_right: bool) -> bool:
    with _tactile_lock:
        return bool(_tactile_valid[1 if is_right else 0])


class SerialHandController:
    """Minimal dexterous-hand protocol implementation used by policy mode."""

    def __init__(self, port_name: str, is_right: bool, baudrate: int):
        self.port_name = port_name
        self.is_right = is_right
        self.baudrate = baudrate
        self.ser = None
        self.connected = False
        self.force_control_active = False
        self._lock = threading.Lock()
        self._header, self._tail = 0x5A, 0x5D
        self._command, self._command_length = 0x10, 0x11
        self._angle_command, self._angle_query_length = 0xF1, 0x07
        self._angle_frame_size = 12
        self._sensor_command = bytes([0x5A, 0x02, 0x07, 0x00, 0x01, 0x0A, 0x5D])
        self._sensor_frame_size = 172

    @staticmethod
    def _checksum(frame: list[int] | bytes) -> int:
        return sum(frame[1:-2]) & 0xFF if len(frame) >= 3 else 0

    def _finish(self, frame: list[int]) -> bytes:
        frame[-2] = self._checksum(frame)
        return bytes(frame)

    def connect(self) -> bool:
        if not self.port_name:
            return False
        try:
            self.ser = serial.Serial(
                self.port_name,
                self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.05,
            )
            self.connected = bool(self.ser.is_open)
            if self.connected:
                print(
                    f"[Serial] {'RIGHT' if self.is_right else 'LEFT'} hand connected on "
                    f"{self.port_name}"
                )
            return self.connected
        except Exception as exc:
            print(f"[Serial] Error connecting to {self.port_name}: {exc}")
            return False

    def _read_exactly(self, size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = self.ser.read(size - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    def _read_reply(self, expected_command: int, expected_size: int) -> bytes | None:
        deadline = time.monotonic() + max(0.1, float(self.ser.timeout or 0.0) * 4)
        while time.monotonic() < deadline:
            if self._read_exactly(1) != bytes([self._header]):
                continue
            header = self._read_exactly(2)
            if len(header) != 2:
                continue
            command, size = header
            if size < 5 or size > 255:
                continue
            remainder = self._read_exactly(size - 3)
            if len(remainder) != size - 3:
                continue
            frame = bytes([self._header, command, size]) + remainder
            if (
                command == expected_command
                and size == expected_size
                and frame[-1] == self._tail
                and frame[-2] == self._checksum(frame)
            ):
                return frame
        return None

    def _force_request(self, frame: bytes, command: int) -> bool:
        if not self.connected or self.ser is None:
            return False
        try:
            with self._lock:
                self.ser.reset_input_buffer()
                self.ser.write(frame)
                reply = self._read_reply(command, 7)
            return reply is not None and reply[3] == 1 and reply[4] == 0
        except Exception as exc:
            print(f"[Serial] Force-control error on {self.port_name}: {exc}")
            self.connected = False
            return False

    def configure_force_control(self, initial_angles, maximum_angles, thresholds, speed, enables):
        initial = list(initial_angles)
        maximum = list(maximum_angles)
        thresholds = list(thresholds)
        speed = list(speed)
        enables = list(enables)
        if len(initial) != 6 or len(maximum) != 6 or len(speed) != 6 or len(enables) != 6 or len(thresholds) != 5:
            raise ValueError("invalid native force-control parameter lengths")
        if any(not 0 <= int(v) <= 90 for v in initial + maximum):
            raise ValueError("hand angles must be in 0..90 degrees")
        if any(not 20 <= int(v) <= 1000 for v in thresholds):
            raise ValueError("hand force thresholds must be in 20..1000")
        if any(not 20 <= int(v) <= 200 for v in speed):
            raise ValueError("hand force speeds must be in 20..200")
        frame = [self._header, 0x40, 0x28, 0, enables[0], speed[0], initial[0], maximum[0]]
        for index in range(1, 6):
            threshold = int(thresholds[index - 1])
            frame.extend([enables[index], speed[index], initial[index], maximum[index], threshold >> 8, threshold & 0xFF])
        frame.extend([0, self._tail])
        return self._force_request(self._finish(frame), 0x40)

    def set_force_control(self, enabled: bool) -> bool:
        frame = [self._header, 0x4A, 0x07, 0, int(enabled), 0, self._tail]
        success = self._force_request(self._finish(frame), 0x4A)
        if success:
            self.force_control_active = bool(enabled)
        return success

    def start_force_control(self) -> bool:
        return self.set_force_control(True)

    def stop_force_control(self) -> bool:
        return self.set_force_control(False)

    def query_force_control_status(self) -> list[int] | None:
        if not self.connected or self.ser is None:
            return None
        frame = self._finish([self._header, 0x4B, 0x07, 0, 0, 0, self._tail])
        try:
            with self._lock:
                self.ser.reset_input_buffer()
                self.ser.write(frame)
                reply = self._read_reply(0x4B, 0x0D)
        except Exception:
            return None
        return list(reply[5:11]) if reply is not None else None

    def wait_for_force_control_idle(self, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            states = self.query_force_control_status()
            if states is not None and not any(states):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(0.05, remaining))

    def send_angles(self, angles) -> None:
        if not self.connected or self.ser is None:
            return
        values = list(angles)
        if len(values) != 6:
            raise ValueError("hand angle command must contain six values")
        # Match the working teleoperation protocol exactly:
        # [header, command, length, enable, angle, ... , reserved, tail].
        frame = [self._header, self._command, self._command_length, 0x01]
        for value in values:
            frame.extend([int(value), 0x01])
        frame[-1] = 0x00
        frame.append(self._tail)
        try:
            with self._lock:
                self.ser.write(self._finish(frame))
        except Exception as exc:
            print(f"[Serial] Write error on {self.port_name}: {exc}")
            self.connected = False

    def read_angles(self) -> list[int] | None:
        if not self.connected or self.ser is None:
            return None
        query = self._finish([self._header, self._angle_command, self._angle_query_length, 0, 0, 0, self._tail])
        try:
            with self._lock:
                self.ser.reset_input_buffer()
                self.ser.write(query)
                data = self._read_exactly(self._angle_frame_size)
        except Exception:
            return None
        if (
            len(data) != self._angle_frame_size
            or data[0:2] != bytes([self._header, self._angle_command])
            or data[2] not in (0x0B, self._angle_frame_size)
            or data[3] != 1
            or data[-2] != self._checksum(data)
            or data[-1] != self._tail
        ):
            return None
        return list(data[4:10])

    def read_tactile(self) -> None:
        if not self.connected or self.ser is None:
            return
        try:
            with self._lock:
                self.ser.reset_input_buffer()
                self.ser.write(self._sensor_command)
                data = self._read_exactly(self._sensor_frame_size)
            if len(data) != self._sensor_frame_size:
                return
            raw = struct.unpack(">80H", data[10:170])
            aggregates = [sum(raw[i * 16 : (i + 1) * 16]) / 3000.0 for i in range(5)]
            _update_tactile(self.is_right, aggregates, list(raw))
        except Exception:
            return

    def close(self) -> None:
        if self.force_control_active:
            self.stop_force_control()
        self.connected = False
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass


class _HandDriver:
    SerialHandController = SerialHandController
    reset_tactile_data = staticmethod(_reset_tactile_data)
    get_force_control_config = staticmethod(_get_force_control_config)
    get_shared_data = staticmethod(_get_tactile_aggregate)
    get_shared_taxels = staticmethod(_get_tactile_taxels)
    has_tactile_data = staticmethod(_has_tactile_data)


class RealSenseCameraSource:
    """Capture and crop the same RealSense image used by data collection.

    Collection uses a 1280x720 RGB stream and ROI x=534, y=239,
    width=640, height=480.  The policy receives RGB uint8 (480, 640, 3).
    """

    RAW_IMAGE_SHAPE = (720, 1280, 3)
    IMAGE_SHAPE = (480, 640, 3)
    CROP_X = 534
    CROP_Y = 239

    def __init__(
        self,
        stop_event: threading.Event,
        scale: float = 1.0,
        serial_number: str | None = None,
        stale_after: float = DEFAULT_CAMERA_TIMEOUT,
    ) -> None:
        if abs(float(scale) - 1.0) > 1e-9:
            raise ValueError("RealSense camera scale must be 1.0; training uses the fixed 640x480 ROI")
        self.stop_event = stop_event
        self.serial_number = str(serial_number) if serial_number else None
        self.stale_after = float(stale_after)
        self.rs = None
        self.pipeline = None
        self.thread: threading.Thread | None = None
        self.condition = threading.Condition()
        self.latest: dict[str, Any] | None = None
        self.failure: Exception | None = None
        self.frame_number = 0

    def start(self) -> None:
        try:
            self.rs = importlib.import_module("pyrealsense2")
        except ImportError as exc:
            raise RuntimeError(
                "RealSense dependency pyrealsense2 is required"
            ) from exc

        self.pipeline = self.rs.pipeline()
        config = self.rs.config()
        if self.serial_number:
            config.enable_device(self.serial_number)
        config.enable_stream(
            self.rs.stream.color,
            1280,
            720,
            self.rs.format.rgb8,
            30,
        )
        try:
            self.pipeline.start(config)
        except Exception:
            self.pipeline = None
            raise

        self.thread = threading.Thread(
            target=self._capture_loop,
            name="realsense-color-camera",
            daemon=True,
        )
        self.thread.start()
        print("[Camera] RealSense RGB 1280x720 @ 30 FPS capture started; ROI=(x=534,y=239,w=640,h=480).")

    def _capture_loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                frames = self.pipeline.wait_for_frames(timeout_ms=1000)
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                image = np.asanyarray(color_frame.get_data())
                if image.shape != self.RAW_IMAGE_SHAPE or image.dtype != np.uint8:
                    raise ValueError(
                        f"RealSense color frame must be RGB uint8 {self.RAW_IMAGE_SHAPE}, "
                        f"got shape={image.shape}, dtype={image.dtype}"
                    )
                image = image[
                    self.CROP_Y:self.CROP_Y + self.IMAGE_SHAPE[0],
                    self.CROP_X:self.CROP_X + self.IMAGE_SHAPE[1],
                ]
                if image.shape != self.IMAGE_SHAPE:
                    raise ValueError(f"RealSense ROI has unexpected shape {image.shape}")
                image = np.ascontiguousarray(image)
                captured_at = time.monotonic()
                with self.condition:
                    self.frame_number += 1
                    self.latest = {
                        "color": image,
                        "frame_number": self.frame_number,
                        "captured_at": captured_at,
                    }
                    self.condition.notify_all()
        except Exception as exc:
            self.failure = exc
            if not self.stop_event.is_set():
                print(f"[Camera] RealSense capture failed: {exc}", file=sys.stderr)
                self.stop_event.set()

    def wait_for_frame(self, timeout: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self.condition:
            while self.latest is None and self.failure is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.condition.wait(remaining)
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            if self.failure is not None:
                raise RuntimeError(f"camera capture failed: {self.failure}")
            if self.latest is None:
                raise RuntimeError("camera frame is unavailable")
            age = time.monotonic() - float(self.latest["captured_at"])
            if age > self.stale_after:
                raise RuntimeError(f"camera frame is stale ({age:.3f} s old)")
            return {
                "color": self.latest["color"].copy(),
                "frame_number": int(self.latest["frame_number"]),
                "captured_at": float(self.latest["captured_at"]),
            }

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.thread = None
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            finally:
                self.pipeline = None
        print("[Camera] RealSense closed.")


class PolicyHands:
    """Read hand feedback; deployment uses position-only hand commands.

    The ACT hand output is ignored. The right hand is held at the fixed
    collection-side closed posture, while the left hand is read-only. Native
    force-control is intentionally not started or stopped here.
    """

    def __init__(self, args: argparse.Namespace, sides: tuple[str, ...] = SIDES):
        self.args = args
        self.sides = tuple(sides)
        self.driver = _HandDriver
        self.controllers: dict[str, Any] = {}
        self.open_state = {side: True for side in self.sides}
        self.measured_angles: dict[str, np.ndarray | None] = {
            side: None for side in self.sides
        }
        self.last_action: dict[str, bool | None] = {
            side: None for side in self.sides
        }
        self.read_only = False

    def start(self, read_only: bool = False) -> None:
        self.read_only = bool(read_only)
        ports = {
            "right": self.args.right_hand_port,
            "left": self.args.left_hand_port,
        }
        self.driver.reset_tactile_data()
        try:
            for side in self.sides:
                if not ports[side]:
                    raise ValueError(f"--{side}-hand-port is required")
                controller = self.driver.SerialHandController(
                    ports[side], side == "right", self.args.hand_baud
                )
                if not controller.connect():
                    raise RuntimeError(
                        f"{side} hand connection failed on {ports[side]}"
                    )
                self.controllers[side] = controller
                # The right hand is the task hand. Keep the left hand exactly
                # as found at startup and only close the right hand.
                if not self.read_only and side == "right":
                    self.set_open("right", False)

            deadline = time.monotonic() + self.args.feedback_timeout
            last_error: Exception | None = None
            while time.monotonic() < deadline:
                try:
                    self.feedback()
                    print("[Hands] Feedback and binary actions ready.")
                    return
                except RuntimeError as exc:
                    last_error = exc
                    time.sleep(0.02)
            raise RuntimeError(f"hand feedback startup timed out: {last_error}")
        except Exception:
            self.stop()
            raise

    def set_open(self, side: str, is_open: bool) -> None:
        # Hand actions are deliberately position-only in this deployment.
        # The right-hand fixed closed pose comes from connect2.py collection
        # settings; no 0x40/0x4A native-force command is sent here.
        is_open = bool(is_open)
        if side not in self.controllers:
            self.open_state[side] = is_open
            return
        if self.last_action[side] == is_open:
            self.open_state[side] = is_open
            return
        if side == "right" and not is_open:
            config = self.driver.get_force_control_config(True)
            initial_angles = list(config["initial_angles"])
            controller = self.controllers[side]
            controller.send_angles(initial_angles)
            time.sleep(0.2)
            controller.send_angles(initial_angles)
        # The left hand is never commanded.
        self.open_state[side] = is_open
        self.last_action[side] = is_open

    def apply_action(self, actions: Mapping[str, tuple[np.ndarray, bool]]) -> None:
        # Ignore policy hand outputs. The right hand is continuously refreshed
        # with the fixed position-only closed pose; the left hand receives no
        # command and therefore remains at its startup posture.
        if "right" in self.controllers:
            self.set_open("right", False)
            config = self.driver.get_force_control_config(True)
            self.controllers["right"].send_angles(config["initial_angles"])

    def feedback(self) -> dict[str, dict[str, Any]]:
        values: dict[str, dict[str, Any]] = {}
        for side, controller in self.controllers.items():
            controller.read_tactile()
            angles = controller.read_angles()
            if angles is None:
                raise RuntimeError(f"{side} hand angle feedback unavailable")
            angles_array = _finite_vector(
                f"{side} hand angles", angles, HAND_ANGLE_COUNT
            )
            is_right = side == "right"
            if not self.driver.has_tactile_data(is_right):
                raise RuntimeError(f"{side} hand tactile feedback unavailable")
            aggregates_all = self.driver.get_shared_data()
            offset = 5 if is_right else 0
            aggregates = _finite_vector(
                f"{side} tactile aggregate",
                aggregates_all[offset : offset + 5],
                5,
            )
            taxels = _finite_vector(
                f"{side} taxels",
                self.driver.get_shared_taxels(is_right),
                TAXEL_COUNT,
            )
            self.measured_angles[side] = angles_array.copy()
            values[side] = {
                "angles_deg": angles_array,
                "tactile_aggregate": aggregates,
                "taxels": taxels,
                "hand_open": float(self.open_state[side]),
            }
        return values

    def stop(self) -> None:
        # Do not send force-mode stop/reset or left-hand commands. This policy
        # owns only right-arm joints and the right-hand position hold.
        for side, controller in list(self.controllers.items()):
            try:
                controller.close()
            except Exception as exc:
                print(f"[Hands] {side} cleanup failed: {exc}", file=sys.stderr)
        self.controllers.clear()


@dataclass
class PolicyArm:
    side: str
    ip: str
    api: Any
    max_joint_step_rad: float
    servo_t: float
    servo_ah_t: float
    servo_gain: float
    allow_limit_query_failure: bool = False

    def __post_init__(self) -> None:
        self.joints = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.velocities = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.tcp_pose = np.zeros(6, dtype=np.float64)
        self.lower = np.full(JOINT_COUNT, -math.pi, dtype=np.float64)
        self.upper = np.full(JOINT_COUNT, math.pi, dtype=np.float64)
        self.connected = False
        self.read_only = False

    def _query_limits(self) -> None:
        query = getattr(self.api, "getJointsPositionRange", None)
        if not callable(query):
            query = getattr(self.api, "getJointsSoftLimitRange", None)
        if not callable(query):
            raise RuntimeError("DianaApi has no joint-limit query")
        lower = [0.0] * JOINT_COUNT
        upper = [0.0] * JOINT_COUNT
        if query(lower, upper, ipAddress=self.ip) is False:
            raise RuntimeError("Diana joint-limit query failed")
        self.lower = _finite_vector(f"{self.side} lower joint limits", lower, 7)
        self.upper = _finite_vector(f"{self.side} upper joint limits", upper, 7)
        if np.any(self.lower >= self.upper):
            raise RuntimeError(f"{self.side} joint limits are invalid")

    def connect(self, read_only: bool = False) -> None:
        self.read_only = bool(read_only)
        if self.api.initSrv((self.ip, 0, 0, 0, 0, 0)) is False:
            raise RuntimeError(f"{self.side} arm initSrv failed at {self.ip}")
        self.connected = True
        try:
            get_count = getattr(self.api, "getJointCount", None)
            if callable(get_count):
                count = int(get_count(ipAddress=self.ip))
                if count != JOINT_COUNT:
                    raise RuntimeError(
                        f"{self.side} arm reports {count} joints, expected 7"
                    )
            try:
                self._query_limits()
            except Exception:
                if not self.allow_limit_query_failure:
                    raise
                print(
                    f"[Arm] {self.side} limit query failed; using +/-pi fallback.",
                    file=sys.stderr,
                )
            # if not self.read_only:
            #     if self.api.releaseBrake(self.ip) is False:
            #         raise RuntimeError(f"{self.side} arm releaseBrake failed")
            #     # Diana API V2.16 requires a two-second delay after releaseBrake.
            #     time.sleep(2.0)
            self.feedback()
            mode = "read-only" if self.read_only else "ready"
            print(f"[Arm] {self.side.upper()} {mode} at {self.ip}.")
        except Exception:
            self.cleanup()
            raise

    def feedback(self) -> None:
        joints = [0.0] * JOINT_COUNT
        velocities = [0.0] * JOINT_COUNT
        tcp_pose = [0.0] * 6
        if self.api.getJointPos(joints, ipAddress=self.ip) is False:
            raise RuntimeError(f"{self.side} getJointPos failed")
        if self.api.getJointAngularVel(velocities, ipAddress=self.ip) is False:
            raise RuntimeError(f"{self.side} getJointAngularVel failed")
        if self.api.getTcpPos(tcp_pose, ipAddress=self.ip) is False:
            raise RuntimeError(f"{self.side} getTcpPos failed")
        self.joints = _finite_vector(f"{self.side} joints", joints, JOINT_COUNT)
        self.velocities = _finite_vector(
            f"{self.side} joint velocities", velocities, JOINT_COUNT
        )
        self.tcp_pose = _finite_vector(f"{self.side} TCP pose", tcp_pose, 6)

    def command(self, requested: Any) -> np.ndarray:
        requested_array = _finite_vector(
            f"{self.side} action joints", requested, JOINT_COUNT
        )
        target = np.clip(requested_array, self.lower, self.upper)
        if self.max_joint_step_rad > 0.0:
            target = np.clip(
                target,
                self.joints - self.max_joint_step_rad,
                self.joints + self.max_joint_step_rad,
            )
            target = np.clip(target, self.lower, self.upper)
        result = self.api.servoJ(
            target.tolist(),
            t=self.servo_t,
            ah_t=self.servo_ah_t,
            gain=self.servo_gain,
            ipAddress=self.ip,
        )
        if result is False:
            raise RuntimeError(f"{self.side} servoJ rejected the action")
        return target

    def cleanup(self) -> None:
        if not self.connected:
            return
        try:
            if not self.read_only:
                self.api.stop(self.ip)
        finally:
            try:
                pass
                # if not self.read_only:
                #     hold_brake = getattr(self.api, "holdBrake", None)
                #     if callable(hold_brake):
                #         pass
                #         # hold_brake(self.ip)
            finally:
                self.api.destroySrv(self.ip)
                self.connected = False


def load_initial_joints(path: str | Path = DEFAULT_INITIAL_JOINTS_PATH) -> dict[str, tuple[float, ...]]:
    """Load the saved pose, falling back to a known-safe Diana pose."""
    path = Path(path)
    if not path.exists():
        return {side: tuple(values) for side, values in DEFAULT_INITIAL_JOINTS.items()}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = {}
        for side in SIDES:
            values = tuple(float(value) for value in payload[side])
            if len(values) != JOINT_COUNT or not all(math.isfinite(value) for value in values):
                raise ValueError(f"{side} initial pose must contain seven finite joints")
            result[side] = values
        print(f"[Arm] Using initial pose from {path}.")
        return result
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[Arm] Could not load {path}: {exc}; using built-in pose.", file=sys.stderr)
        return {side: tuple(values) for side, values in DEFAULT_INITIAL_JOINTS.items()}


def _change_arm_control_mode(
    api: Any,
    arm: PolicyArm,
    mode: Any,
    mode_name: str,
    settle: bool = False,
) -> None:
    """Switch an arm mode with the same retries used by teleoperation."""
    change_mode = getattr(api, "changeControlMode", None)
    mode_enum = getattr(api, "mode_e", None)
    if not callable(change_mode) or mode_enum is None:
        raise RuntimeError("DianaApi changeControlMode/mode_e is required")

    if settle:
        stop = getattr(api, "stop", None)
        if callable(stop):
            stop(arm.ip)
        time.sleep(INITIAL_ARM_MODE_SETTLE_SECONDS)

        # Some firmware exposes Cartesian impedance as a force task and
        # accepts leaveForceMode as the mode transition itself.
        # if mode == getattr(mode_enum, "T_MODE_CART_IMPEDANCE", None):
        #     leave_force_mode = getattr(api, "leaveForceMode", None)
        #     if callable(leave_force_mode) and leave_force_mode(
        #         mode, ipAddress=arm.ip
        #     ):
        #         print(f"[Arm] {arm.side.upper()} controller mode: {mode_name}.")
        #         return

        deadline = time.monotonic() + INITIAL_ARM_MODE_SWITCH_TIMEOUT
        while time.monotonic() < deadline:
            if change_mode(mode, ipAddress=arm.ip):
                print(f"[Arm] {arm.side.upper()} controller mode: {mode_name}.")
                return
            time.sleep(INITIAL_ARM_MODE_RETRY_PERIOD)
    else:
        for attempt in range(INITIAL_ARM_MODE_RETRY_COUNT):
            if change_mode(mode, ipAddress=arm.ip):
                print(f"[Arm] {arm.side.upper()} controller mode: {mode_name}.")
                return
            if attempt + 1 < INITIAL_ARM_MODE_RETRY_COUNT:
                time.sleep(INITIAL_ARM_MODE_RETRY_PERIOD)

    # if settle and mode == getattr(mode_enum, "T_MODE_CART_IMPEDANCE", None):
    #     leave_force_mode = getattr(api, "leaveForceMode", None)
    #     if callable(leave_force_mode) and leave_force_mode(
    #         mode, ipAddress=arm.ip
    #     ):
    #         print(f"[Arm] {arm.side.upper()} controller mode: {mode_name}.")
    #         return
    raise RuntimeError(f"{arm.side} failed to switch to {mode_name}")


def move_arms_to_initial_pose(
    arms: Mapping[str, PolicyArm],
    api: Any,
    initial_joints: Mapping[str, tuple[float, ...]],
    stop_event: threading.Event,
    controlled_sides: tuple[str, ...] = ("right",),
) -> None:
    """Disabled startup motion/mode switching for policy deployment.

    The deployed policy must not switch the robot into position mode or move
    either arm to a preset pose.  This function is retained only for legacy
    compatibility and intentionally performs no operation.
    """
    return

    # Legacy startup-motion implementation intentionally disabled below.
    controlled_sides = tuple(controlled_sides)
    if not controlled_sides:
        return
    mode_enum = getattr(api, "mode_e", None)
    change_mode = getattr(api, "changeControlMode", None)
    if mode_enum is None or not callable(change_mode):
        raise RuntimeError("DianaApi changeControlMode/mode_e is required for startup")

    # Disabled intentionally for policy deployment.  Do not switch either
    # arm into the vendor position mode before inference starts; the robot
    # remains in its current controller mode and the normal servoJ commands
    # are sent directly.
    # for side in controlled_sides:
    #     _change_arm_control_mode(
    #         api,
    #         arms[side],
    #         mode_enum.T_MODE_POSITION,
    #         "position mode",
    #     )

    pending = set(controlled_sides)
    for side in controlled_sides:
        target = list(initial_joints[side])
        if len(target) != JOINT_COUNT:
            raise RuntimeError(f"{side} initial pose must contain seven joints")
        if api.moveJToTarget(
            target,
            INITIAL_MOVE_VELOCITY,
            INITIAL_MOVE_ACCELERATION,
            ipAddress=arms[side].ip,
        ) is False:
            for pending_side in pending:
                try:
                    api.stop(arms[pending_side].ip)
                except Exception:
                    pass
            raise RuntimeError(f"{side} initial arm move was rejected")

    deadline = time.monotonic() + INITIAL_MOVE_TIMEOUT
    stable = {side: 0 for side in controlled_sides}
    print(f"[Arm] Moving {', '.join(controlled_sides)} arm(s) to the initial joint pose.")
    while pending:
        if stop_event.is_set():
            raise RuntimeError("initial arm move interrupted")
        if time.monotonic() >= deadline:
            for side in pending:
                api.stop(arms[side].ip)
            raise RuntimeError("timed out waiting for the initial arm pose")
        for side in tuple(pending):
            ip = arms[side].ip
            state = int(api.getRobotState(ip))
            if state not in (0, 2):
                raise RuntimeError(f"{side} arm entered state {state} during initial move")
            joints = [0.0] * JOINT_COUNT
            if api.getJointPos(joints, ipAddress=ip) is False:
                stable[side] = 0
                continue
            error = max(abs(float(current) - float(goal)) for current, goal in zip(joints, initial_joints[side]))
            if state == 2 and error <= INITIAL_POSITION_TOLERANCE:
                stable[side] += 1
                if stable[side] >= INITIAL_STABLE_POLLS:
                    pending.remove(side)
                    print(f"[Arm] {side.upper()} initial pose reached.")
            else:
                stable[side] = 0
        stop_event.wait(0.01)

    for side in controlled_sides:
        _change_arm_control_mode(
            api,
            arms[side],
            mode_enum.T_MODE_CART_IMPEDANCE,
            "Cartesian impedance mode",
            settle=True,
        )
        arms[side].feedback()


def _ft_crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x8C if crc & 1 else 0)
    return crc


def _decode_ft_frame(frame: bytes) -> tuple[float, ...]:
    if len(frame) != 12 or frame[:2] != b"\xAA\x55":
        raise ValueError("invalid M4313M1A frame")
    if _ft_crc8(frame[2:11]) != frame[11]:
        raise ValueError("M4313M1A CRC check failed")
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
    decoded = []
    for value, width in zip(fields, widths):
        magnitude = value & ((1 << (width - 1)) - 1)
        decoded.append(-magnitude / 10.0 if value & (1 << (width - 1)) else magnitude / 10.0)
    return tuple(decoded)


class _ForceFrameParser:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self.buffer.extend(data)
        frames = []
        while True:
            index = self.buffer.find(b"\xAA\x55")
            if index < 0:
                self.buffer[:] = b"\xAA" if self.buffer[-1:] == b"\xAA" else b""
                return frames
            if index:
                del self.buffer[:index]
            if len(self.buffer) < 12:
                return frames
            candidate = bytes(self.buffer[:12])
            if _ft_crc8(candidate[2:11]) != candidate[11]:
                del self.buffer[0]
                continue
            del self.buffer[:12]
            frames.append(candidate)


class M4313M1AReader:
    """Inline reader for the six-axis 8E1 M4313M1A sensor protocol."""

    def __init__(self, port: str, baudrate: int, stop_event: threading.Event, stale_after: float):
        self.port = port
        self.baudrate = baudrate
        self.stop_event = stop_event
        self.stale_after = stale_after
        self.connection = None
        self.thread: threading.Thread | None = None
        self.parser = _ForceFrameParser()
        self.latest_values: tuple[float, ...] | None = None
        self.latest_at: float | None = None
        self.lock = threading.Lock()

    def start(self) -> None:
        self.connection = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_EVEN,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.1,
        )
        self.connection.reset_input_buffer()
        self.thread = threading.Thread(target=self._run, name="act-force-reader", daemon=True)
        self.thread.start()
        print(f"[Force] M4313M1A ready on {self.port} ({self.baudrate} baud, 8E1).")

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                chunk = self.connection.read(self.connection.in_waiting or 12)
                received_at = time.monotonic()
                for frame in self.parser.feed(chunk):
                    values = _decode_ft_frame(frame)
                    with self.lock:
                        self.latest_values = values
                        self.latest_at = received_at
        except (OSError, serial.SerialException) as exc:
            if not self.stop_event.is_set():
                print(f"[Force] Serial failure on {self.port}: {exc}", file=sys.stderr)
                self.stop_event.set()

    def snapshot(self) -> list[float] | None:
        with self.lock:
            if self.latest_values is None or self.latest_at is None:
                return None
            if time.monotonic() - self.latest_at > self.stale_after:
                return None
            return list(self.latest_values)

    def stop(self) -> None:
        if self.thread is not None:
            self.thread.join(timeout=0.5)
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception:
                pass
        self.connection = None
        self.thread = None


class ForceSource:
    """Read and baseline the right M4313M1A sensor for logging only."""

    def __init__(self, args: argparse.Namespace, stop_event: threading.Event):
        if not args.right_force_torque_port:
            raise ValueError("--right-force-torque-port is required")
        self.reader = M4313M1AReader(
            args.right_force_torque_port,
            args.force_torque_baud,
            stop_event,
            stale_after=args.force_torque_timeout,
        )
        self.feedback_timeout = args.feedback_timeout
        self.baseline: np.ndarray | None = None

    def _raw_snapshot(self) -> np.ndarray | None:
        values = self.reader.snapshot()
        if values is None:
            return None
        return _finite_vector(
            "right force-torque feedback", values, POLICY_FORCE_DIM
        )

    def start(self) -> None:
        try:
            self.reader.start()
            deadline = time.monotonic() + self.feedback_timeout
            while time.monotonic() < deadline:
                values = self._raw_snapshot()
                if values is not None:
                    print(
                        "[Force] Right sensor ready for CSV logging. "
                        "The model still receives zeros."
                    )
                    return
                time.sleep(0.02)
            raise RuntimeError(
                "right force-torque sensor did not provide fresh frames"
            )
        except Exception:
            self.stop()
            raise

    def snapshot(self) -> np.ndarray:
        """Return the baseline-relative right-arm wrench. Not a model input."""
        values = self._raw_snapshot()
        if values is None:
            raise RuntimeError("right force-torque feedback unavailable or stale")
        if self.baseline is None:
            self.baseline = values.copy()
        return values - self.baseline

    def stop(self) -> None:
        self.reader.stop()


class PolicyInputLogger:
    """Persist the exact post-acquisition observation used by policy inference."""

    def __init__(
        self,
        path: str,
        camera_names: tuple[str, ...] = ("color",),
        camera_scale: float = DEFAULT_CAMERA_SCALE,
    ):
        try:
            self.h5py = importlib.import_module("h5py")
        except ImportError as exc:
            raise RuntimeError("h5py is required when --input-log is enabled") from exc
        output = Path(path).expanduser()
        if output.exists():
            raise FileExistsError(f"input log already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        self.path = output
        self.camera_names = tuple(camera_names)
        self.file = self.h5py.File(str(output), "w")
        self.count = 0
        self.datasets: dict[str, Any] = {}
        self.baseline_logged = False
        self.file.require_group("images")
        self.file.attrs["format"] = "act-real-policy-input-v1"
        self.file.attrs["camera_crop"] = (
            f"realsense_roi_x{RealSenseCameraSource.CROP_X}"
            f"_y{RealSenseCameraSource.CROP_Y}"
            f"_{RealSenseCameraSource.IMAGE_SHAPE[1]}x{RealSenseCameraSource.IMAGE_SHAPE[0]}"
        )
        self.file.attrs["camera_crop_top_fraction"] = 0.0
        self.file.attrs["camera_roi_x"] = RealSenseCameraSource.CROP_X
        self.file.attrs["camera_roi_y"] = RealSenseCameraSource.CROP_Y
        self.file.attrs["camera_roi_width"] = RealSenseCameraSource.IMAGE_SHAPE[1]
        self.file.attrs["camera_roi_height"] = RealSenseCameraSource.IMAGE_SHAPE[0]
        self.file.attrs["camera_scale"] = 1.0
        self.file.attrs["camera_color_order"] = "RGB"
        self.file.attrs["camera_names"] = ",".join(self.camera_names)
        self.file.attrs["force_order"] = "model input zeros (6,); measured wrench is the CSV log"
        self.file.attrs["force_preprocessing"] = "model input is zeros; CSV is current minus startup baseline"
        self.file.attrs["model"] = "detr_vae visual 7D right arm"
        self.file.attrs["raw_hand_action"] = (
            "denormalized ACT hand outputs before hysteresis; order: right, left"
        )

    def set_force_baseline(self, baseline: np.ndarray | None) -> None:
        if baseline is not None and not self.baseline_logged:
            self.file.create_dataset("force_baseline", data=np.asarray(baseline, dtype=np.float32))
            self.baseline_logged = True

    def _create(self, name: str, shape: tuple[int, ...], dtype: str) -> Any:
        parent = str(Path(name).parent)
        if parent != ".":
            self.file.require_group(parent)
        dataset = self.file.create_dataset(
            name,
            shape=(0,) + shape,
            maxshape=(None,) + shape,
            dtype=dtype,
            chunks=True,
            compression="lzf" if name.startswith("images/") else None,
        )
        self.datasets[name] = dataset
        return dataset

    def append(self, observation: Mapping[str, Any]) -> int:
        qpos = np.asarray(observation["qpos"], dtype=np.float32)
        qvel = np.asarray(observation.get("qvel", np.zeros(16)), dtype=np.float32)
        force = np.asarray(observation["force"], dtype=np.float32)
        tactile = np.asarray(observation.get("tactile", np.zeros((2, 5, 16))), dtype=np.float32)
        if qpos.shape != (16,) or qvel.shape != (16,) or force.shape != (POLICY_FORCE_DIM,) or tactile.shape != (2, 5, 16):
            raise ValueError("observation shapes do not match ACT input logger schema")
        images = observation.get("images") or {}
        image_values = [np.asarray(images[name], dtype=np.uint8) for name in self.camera_names]
        if any(image.ndim != 3 or image.shape[2] != 3 for image in image_values):
            raise ValueError("input log requires HxWx3 camera images")
        if any(image.shape != (480, 640, 3) for image in image_values):
            raise ValueError("input log images must have shape (480, 640, 3)")
        image_shape = tuple(image_values[0].shape)

        schemas = {
            "qpos": (qpos, (16,), "f4"),
            "qvel": (qvel, (16,), "f4"),
            "force": (force, (POLICY_FORCE_DIM,), "f4"),
            "tactile": (tactile, (2, 5, 16), "f4"),
            "timestamp": (float(observation.get("timestamp", self.count)), (), "f8"),
            "frame_number": (int(images.get("frame_number", -1)), (), "i8"),
        }
        schemas["action"] = (np.full(16, np.nan, dtype=np.float32), (16,), "f4")
        schemas["raw_hand_action"] = (
            np.full(2, np.nan, dtype=np.float32),
            (2,),
            "f4",
        )
        row = self.count
        for name, (value, shape, dtype) in schemas.items():
            dataset = self.datasets.get(name)
            if dataset is None:
                dataset = self._create(name, shape, dtype)
            if tuple(dataset.shape[1:]) != shape:
                raise ValueError(f"input log schema mismatch for {name}")
            dataset.resize(self.count + 1, axis=0)
            dataset[self.count] = value
        for name, image in zip(self.camera_names, image_values):
            dataset = self.datasets.get(f"images/{name}")
            if dataset is None:
                dataset = self._create(f"images/{name}", image_shape, "u1")
                dataset.attrs["source"] = "RealSense RGB color stream (640x480)"
            if tuple(dataset.shape[1:]) != image_shape:
                raise ValueError(f"input log image shape changed for {name}")
            dataset.resize(self.count + 1, axis=0)
            dataset[self.count] = image
        self.count += 1
        return row

    def set_action(self, row: int, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (16,):
            raise ValueError("logged action must have shape (16,)")
        dataset = self.datasets.get("action")
        if dataset is None or row < 0 or row >= self.count:
            raise IndexError("invalid input-log action row")
        dataset[row] = action

    def set_raw_hand_action(self, row: int, action: Any | None) -> None:
        """Store denormalized continuous right/left hand outputs."""
        if action is None:
            return
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("raw hand action must contain two finite values")
        dataset = self.datasets.get("raw_hand_action")
        if dataset is None or row < 0 or row >= self.count:
            raise IndexError("invalid input-log raw hand action row")
        dataset[row] = values

    def close(self) -> None:
        if getattr(self, "file", None) is not None:
            self.file.attrs["samples"] = self.count
            self.file.flush()
            self.file.close()
            self.file = None


class ForceCsvLogger:
    """Append the measured right-arm wrench. This is not the model input.

    Each row is the baseline-relative M4313M1A reading for one control cycle:
    current sample minus the first finite sample after the sensor starts.
    """

    COLUMNS = (
        "timestamp_s",
        "fx_n",
        "fy_n",
        "fz_n",
        "mx_nm",
        "my_nm",
        "mz_nm",
    )

    def __init__(self, path: str):
        output = Path(path).expanduser()
        if output.exists():
            raise FileExistsError(f"force log already exists: {output}")
        if output.suffix.lower() != ".csv":
            raise ValueError(f"force log path must end in .csv: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        self.path = output.resolve()
        self.count = 0
        self._file = output.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.COLUMNS)
        self._saved_notice = False
        self.save()

    def append(self, timestamp: float, force: np.ndarray) -> None:
        if self._file is None:
            raise RuntimeError("force log is already closed")
        values = np.asarray(force, dtype=np.float64).reshape(-1)
        if values.shape != (POLICY_FORCE_DIM,) or not np.all(np.isfinite(values)):
            raise ValueError("force log requires 6 finite force/torque values")
        self._writer.writerow([float(timestamp), *values.tolist()])
        self.count += 1
        self._file.flush()

    def save(self, reason: str | None = None) -> Path:
        """Flush the CSV to disk. Safe to call again after Ctrl+C."""
        if self._file is not None:
            self._file.flush()
            os.fsync(self._file.fileno())
        if reason is not None and not self._saved_notice:
            print(
                f"[Force-log] {reason}: wrote {self.count} samples to {self.path}",
                flush=True,
            )
            self._saved_notice = True
        return self.path

    def close(self) -> None:
        if self._file is None:
            return
        self.save()
        self._file.close()
        self._file = None


def _install_force_log_sigint(force_logger: ForceCsvLogger, stop_event: threading.Event) -> None:
    """Flush the force CSV as soon as Ctrl+C is delivered."""

    previous = signal.getsignal(signal.SIGINT)

    def _handler(signum: int, frame: Any) -> None:
        stop_event.set()
        try:
            force_logger.save(reason="Ctrl+C")
        except Exception as exc:
            print(f"[Force-log] save failed: {exc}", file=sys.stderr)
        if callable(previous) and previous not in (signal.SIG_DFL, signal.SIG_IGN):
            previous(signum, frame)
            return
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handler)


def build_observation(
    arms: Mapping[str, PolicyArm],
    hands: PolicyHands | None,
    camera_source: RealSenseCameraSource | None,
    elapsed: float,
    previous_hand: dict[str, float | None],
    dt: float,
) -> dict[str, Any]:
    if hands is None:
        # Keep the old 16D checkpoint schema without opening/checking either
        # hand. The dataset stores the mean flexion angle in qpos, so use the
        # collection-side startup values and zero tactile observations.
        hand_values = {
            "right": {
                "angles_deg": np.asarray(RIGHT_HAND_INITIAL_ANGLES, dtype=np.float32),
                "tactile_aggregate": np.zeros(5, dtype=np.float32),
                "taxels": np.zeros(80, dtype=np.float32),
                "hand_open": 25.0,
            },
            "left": {
                "angles_deg": np.asarray(HAND_INITIAL_ANGLES, dtype=np.float32),
                "tactile_aggregate": np.zeros(5, dtype=np.float32),
                "taxels": np.zeros(80, dtype=np.float32),
                "hand_open": 15.0,
            },
        }
    else:
        hand_values = hands.feedback()
    side_values: dict[str, dict[str, Any]] = {}
    qpos: list[float] = []
    qvel: list[float] = []
    tactile = np.zeros((2, 5, 16), dtype=np.float32)

    for index, side in enumerate(SIDES):
        arm = arms[side]
        arm.feedback()
        hand = hand_values[side]
        hand_state = float(hand["hand_open"])
        prior = previous_hand[side]
        hand_velocity = 0.0 if prior is None else (hand_state - prior) / max(dt, 1e-6)
        qpos.extend(arm.joints.tolist() + [hand_state])
        qvel.extend(arm.velocities.tolist() + [hand_velocity])
        tactile[index] = hand["taxels"].reshape(5, 16)
        side_values[side] = {
            "joints": arm.joints.copy(),
            "joint_velocities": arm.velocities.copy(),
            "tcp_pose": arm.tcp_pose.copy(),
            "angles_deg": hand["angles_deg"].copy(),
            "tactile_aggregate": hand["tactile_aggregate"].copy(),
            "taxels": hand["taxels"].copy(),
            "hand_open": hand_state,
        }
        previous_hand[side] = hand_state

    if camera_source is None:
        images = {
            "color": None,
            "overview_left": None,
            "overview_right": None,
            "frame_number": -1,
        }
    else:
        images = camera_source.snapshot()
    # act_real_policy.py validates this field and forwards it. detr_vae.py
    # drops it before the encoder and the decoder.
    force = np.zeros(POLICY_FORCE_DIM, dtype=np.float32)
    return {
        "qpos": np.asarray(qpos, dtype=np.float32),
        "qvel": np.asarray(qvel, dtype=np.float32),
        "force": force,
        "tactile": tactile,
        "images": images,
        "timestamp": float(elapsed),
        "sides": side_values,
        "hand_angles_deg": {side: side_values[side]["angles_deg"] for side in SIDES},
        "hand_tactile_aggregate": {
            side: side_values[side]["tactile_aggregate"] for side in SIDES
        },
        "hand_taxels": {side: side_values[side]["taxels"] for side in SIDES},
        "arm_joints": {side: side_values[side]["joints"] for side in SIDES},
        "arm_joint_velocities": {
            side: side_values[side]["joint_velocities"] for side in SIDES
        },
        "tcp_pose": {side: side_values[side]["tcp_pose"] for side in SIDES},
    }


def _dry_run_observation() -> dict[str, Any]:
    sides: dict[str, dict[str, Any]] = {}
    for side in SIDES:
        sides[side] = {
            "joints": np.zeros(7, dtype=np.float32),
            "joint_velocities": np.zeros(7, dtype=np.float32),
            "tcp_pose": np.zeros(6, dtype=np.float32),
            "angles_deg": np.zeros(6, dtype=np.float32),
            "tactile_aggregate": np.zeros(5, dtype=np.float32),
            "taxels": np.zeros(80, dtype=np.float32),
            "hand_open": 1.0,
        }
    return {
        "qpos": np.asarray([0.0] * 7 + [1.0] + [0.0] * 7 + [1.0], dtype=np.float32),
        "qvel": np.zeros(16, dtype=np.float32),
        "force": np.zeros(POLICY_FORCE_DIM, dtype=np.float32),
        "tactile": np.zeros((2, 5, 16), dtype=np.float32),
        "images": {
            # Match REAL_TASK_CONFIGS["real_dexman"] and the training HDF5.
            "color": np.zeros((480, 640, 3), dtype=np.uint8),
            "overview_left": np.zeros((480, 640, 3), dtype=np.uint8),
            "overview_right": np.zeros((480, 640, 3), dtype=np.uint8),
            "frame_number": 0,
        },
        "timestamp": 0.0,
        "sides": sides,
        "hand_angles_deg": {side: sides[side]["angles_deg"] for side in SIDES},
        "hand_tactile_aggregate": {
            side: sides[side]["tactile_aggregate"] for side in SIDES
        },
        "hand_taxels": {side: sides[side]["taxels"] for side in SIDES},
        "arm_joints": {side: sides[side]["joints"] for side in SIDES},
        "arm_joint_velocities": {
            side: sides[side]["joint_velocities"] for side in SIDES
        },
        "tcp_pose": {side: sides[side]["tcp_pose"] for side in SIDES},
    }


def _serial_default(environment_name: str) -> str:
    return os.environ.get(environment_name, "")


def _checkpoint_tensor(state_dict: Mapping[str, Any], suffix: str) -> Any:
    """Return the single tensor whose key is ``suffix`` or ends with it."""
    matches = [
        key
        for key in state_dict
        if key == suffix or key.endswith("." + suffix)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"detr_vae checkpoint must contain exactly one {suffix}, "
            f"found {len(matches)}"
        )
    return state_dict[matches[0]]


def _load_checkpoint_state(path: Path) -> Mapping[str, Any]:
    torch = importlib.import_module("torch")
    checkpoint = torch.load(str(path), map_location="cpu")
    if isinstance(checkpoint, Mapping) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"ACT checkpoint must contain a state_dict: {path}")
    return checkpoint


def _load_dataset_stats(path: Path) -> Mapping[str, Any]:
    with path.open("rb") as file:
        if not hasattr(np, "_core"):
            sys.modules.setdefault("numpy._core", np.core)
            sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
        stats = pickle.load(file)
    if not isinstance(stats, Mapping):
        raise ValueError(f"dataset_stats.pkl must be a mapping: {path}")
    return stats


def _assign_act_env(name: str, value: str) -> None:
    """Publish one ACT setting, replacing a value that cannot load this model."""
    previous = os.environ.get(name)
    os.environ[name] = value
    if previous is not None and previous != value:
        print(
            f"[ACT] {name}={previous} does not match this detr_vae.py "
            f"checkpoint; using {value}."
        )


def prepare_detr_vae_checkpoint() -> Path:
    """Point ACT loading at a visual ``detr_vae.py`` checkpoint.

    The default directory is ``right_arm_only_visul_postprocess_data``.
    Architecture sizes are taken from the weights because ``act_real_policy``
    builds the network before ``load_state_dict``.
    """
    ckpt_dir = Path(
        os.environ.get("ACT_CKPT_DIR", str(DEFAULT_CKPT_DIR))
    ).expanduser().resolve()
    ckpt_name = os.environ.get("ACT_CKPT_NAME", DEFAULT_CKPT_NAME)
    ckpt_path = ckpt_dir / ckpt_name
    stats_path = ckpt_dir / "dataset_stats.pkl"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ACT checkpoint does not exist: {ckpt_path}")
    if not stats_path.is_file():
        raise FileNotFoundError(f"ACT dataset statistics do not exist: {stats_path}")

    state_dict = _load_checkpoint_state(ckpt_path)
    force_keys = [key for key in state_dict if "force" in key.lower()]
    if force_keys:
        raise ValueError(
            "This runner deploys detr/models/detr_vae.py, which has no force "
            f"projection. {ckpt_path.name} contains force weights, for example "
            f"{force_keys[0]}."
        )

    action_weight = _checkpoint_tensor(state_dict, "action_head.weight")
    robot_weight = _checkpoint_tensor(state_dict, "input_proj_robot_state.weight")
    position_weight = _checkpoint_tensor(state_dict, "additional_pos_embed.weight")
    query_weight = _checkpoint_tensor(state_dict, "query_embed.weight")
    feedforward_weight = _checkpoint_tensor(
        state_dict, "transformer.encoder.layers.0.linear1.weight"
    )
    action_dim = int(action_weight.shape[0])
    proprio_dim = int(robot_weight.shape[1])
    extra_tokens = int(position_weight.shape[0])
    if action_dim != POLICY_ACTION_DIM or proprio_dim != POLICY_ACTION_DIM:
        raise ValueError(
            "detr_vae.py predicts 7 right-arm joints. "
            f"Got action_head out={action_dim}, "
            f"input_proj_robot_state in={proprio_dim} from {ckpt_path}."
        )
    if extra_tokens != 2:
        raise ValueError(
            "detr_vae.py uses two decoder condition tokens (latent and "
            f"proprioception). Got additional_pos_embed length {extra_tokens} "
            f"from {ckpt_path}."
        )

    stats = _load_dataset_stats(stats_path)
    for key in ("qpos_mean", "qpos_std", "action_mean", "action_std"):
        if key not in stats:
            raise ValueError(f"dataset_stats.pkl does not contain {key}")
        values = np.asarray(stats[key])
        if values.shape != (POLICY_ACTION_DIM,):
            raise ValueError(
                f"{key} must have shape ({POLICY_ACTION_DIM},) for detr_vae.py, "
                f"got {values.shape}"
            )

    hidden_dim = int(action_weight.shape[1])
    chunk_size = int(query_weight.shape[0])
    dim_feedforward = int(feedforward_weight.shape[0])
    os.environ["ACT_CKPT_DIR"] = str(ckpt_dir)
    os.environ["ACT_CKPT_NAME"] = ckpt_name
    _assign_act_env("ACT_CHUNK_SIZE", str(chunk_size))
    _assign_act_env("ACT_HIDDEN_DIM", str(hidden_dim))
    _assign_act_env("ACT_DIM_FEEDFORWARD", str(dim_feedforward))
    os.environ.setdefault("ACT_KL_WEIGHT", "10")
    os.environ.setdefault("ACT_TASK_NAME", "real_dexman")
    print(
        "[ACT] detr_vae.py visual checkpoint: "
        f"{ckpt_path} "
        f"(chunk={chunk_size}, hidden={hidden_dim}, "
        f"feedforward={dim_feedforward}, action=7, force=ignored)"
    )
    return ckpt_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Deploy the visual detr_vae.py right-arm ACT checkpoint "
            "on both Diana arms."
        )
    )
    parser.add_argument(
        "--policy",
        default=str(DEFAULT_POLICY_PATH),
        help="policy module[:symbol] or Python file[:symbol]",
    )
    parser.add_argument("--rate-hz", type=float, default=DEFAULT_RATE_HZ)
    parser.add_argument("--right-arm-ip", default=DEFAULT_RIGHT_ARM_IP)
    parser.add_argument("--left-arm-ip", default=DEFAULT_LEFT_ARM_IP)
    parser.add_argument(
        "--initial-joints",
        default=str(DEFAULT_INITIAL_JOINTS_PATH),
        help="JSON file containing left/right seven-joint startup poses",
    )
    parser.add_argument(
        "--right-hand-port", default=_serial_default("RIGHT_HAND_PORT")
    )
    parser.add_argument(
        "--left-hand-port", default=_serial_default("LEFT_HAND_PORT")
    )
    parser.add_argument("--hand-baud", type=int, default=115200)
    parser.add_argument(
        "--right-force-torque-port",
        "--force-torque-port",
        dest="right_force_torque_port",
        default=_serial_default("RIGHT_FORCE_TORQUE_PORT"),
    )
    parser.add_argument("--force-torque-baud", type=int, default=230400)
    parser.add_argument("--force-torque-timeout", type=float, default=0.5)
    parser.add_argument(
        "--feedback-timeout", type=float, default=DEFAULT_FEEDBACK_TIMEOUT
    )
    parser.add_argument("--camera-timeout", type=float, default=DEFAULT_CAMERA_TIMEOUT)
    parser.add_argument("--camera-scale", type=float, default=DEFAULT_CAMERA_SCALE)
    parser.add_argument("--realsense-serial", "--zed-serial-number", dest="realsense_serial")
    parser.add_argument(
        "--no-camera", action="store_true", help="set recorded image inputs to None"
    )
    parser.add_argument("--allow-limit-query-failure", action="store_true")
    parser.add_argument(
        "--max-joint-step-rad", type=float, default=DEFAULT_MAX_JOINT_STEP_RAD
    )
    parser.add_argument("--servo-ah-t", type=float, default=DEFAULT_SERVO_AH_T)
    parser.add_argument("--servo-gain", type=float, default=DEFAULT_SERVO_GAIN)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="load the policy and validate one observation/action without hardware",
    )
    parser.add_argument(
        "--input-log",
        help="optional HDF5 path for post-preprocessing observations and actions",
    )
    parser.add_argument(
        "--force-log",
        help=(
            "CSV path for the measured right-arm 6-axis wrench. "
            "Values are baseline-relative and are not passed to the model."
        ),
    )
    parser.add_argument(
        "--no-control",
        action="store_true",
        help="read sensors and run inference without any arm or hand commands",
    )
    parser.add_argument(
        "--skip-hands",
        action="store_true",
        help="do not open/check/read/control either hand; retain measured hand placeholders in the 16D runtime observation",
    )
    parser.add_argument(
        "--print",
        dest="print_joints",
        action="store_true",
        help="print the arm joint angles that are fed into the policy (radians)",
    )
    parser.add_argument("--check-dependencies", action="store_true")

    for side in SIDES:
        parser.add_argument(
            f"--{side}-native-force-threshold",
            type=int,
            nargs=5,
            default=tuple([150] * 5),
            metavar=("THUMB", "INDEX", "MIDDLE", "RING", "PINKY"),
        )
        parser.add_argument(
            f"--{side}-native-force-speed",
            type=int,
            nargs=6,
            default=tuple([200] * 6),
            metavar=("TR", "TB", "INDEX", "MIDDLE", "RING", "PINKY"),
        )

    args = parser.parse_args(argv)
    if not 0.0 < args.rate_hz <= 100.0:
        parser.error("--rate-hz must be greater than 0 and at most 100")
    if not 0.03 <= args.servo_ah_t <= 0.2:
        parser.error("--servo-ah-t must be in the Diana API range 0.03-0.2")
    if not 100.0 <= args.servo_gain <= 2000.0:
        parser.error("--servo-gain must be in the Diana API range 100-2000")
    if args.max_joint_step_rad <= 0.0:
        parser.error("--max-joint-step-rad must be greater than zero")
    if not 0.0 < args.camera_scale <= 1.0:
        parser.error("--camera-scale must be greater than zero and at most 1")
    if args.feedback_timeout <= 0.0 or args.force_torque_timeout <= 0.0:
        parser.error("feedback timeouts must be greater than zero")
    if args.force_log is not None and not str(args.force_log).strip():
        parser.error("--force-log requires a CSV path")
    if args.force_log and not args.right_force_torque_port:
        parser.error("--force-log requires --right-force-torque-port")
    for side in SIDES:
        thresholds = getattr(args, f"{side}_native_force_threshold")
        speeds = getattr(args, f"{side}_native_force_speed")
        if any(not 20 <= value <= 1000 for value in thresholds):
            parser.error(f"--{side}-native-force-threshold values must be 20-1000")
        if any(not 20 <= value <= 200 for value in speeds):
            parser.error(f"--{side}-native-force-speed values must be 20-200")
    return args


def _import_diana_api() -> Any:
    # Prefer the vendor package installed on the host, but also make the
    # repository-local SDK directory importable.  The latter is important
    # when this script is launched from a clean shell without PYTHONPATH or
    # DIANA_API_DIR set (the SDK ships with this deployment under bin/).
    candidate_dirs = [
        os.environ.get("DIANA_API_DIR"),
        str(SCRIPT_DIR / "bin"),
    ]
    sdk_dir: Path | None = None
    for directory in candidate_dirs:
        if directory:
            directory = str(Path(directory).expanduser().resolve())
            if directory not in sys.path:
                sys.path.insert(0, directory)
            if sdk_dir is None and (Path(directory) / "DianaApi.py").is_file():
                sdk_dir = Path(directory)

    # The bundled Linux vendor library has no $ORIGIN rpath; libDianaApi.so
    # therefore cannot resolve its sibling libBasicSdk.so/libToolSdk.so when
    # LD_LIBRARY_PATH was not exported before Python started.  Preload those
    # dependencies into the global namespace so DianaApi.py can load them.
    if sdk_dir is not None and sys.platform.startswith("linux"):
        import ctypes

        for library_name in ("libBasicSdk.so", "libToolSdk.so"):
            library_path = sdk_dir / library_name
            if library_path.is_file():
                ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)

    try:
        import DianaApi
    except ModuleNotFoundError as exc:
        if exc.name == "DianaApi":
            raise ModuleNotFoundError(
                "DianaApi.py was not found; set DIANA_API_DIR to "
                "combined_teleop_portable/bin"
            ) from exc
        raise

    return DianaApi


def check_dependencies(args: argparse.Namespace) -> int:
    modules = ["numpy", "serial"]
    if not args.no_camera:
        modules.append("pyrealsense2")
    failures: list[str] = []
    for module_name in modules:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failures.append(f"{module_name}: {exc}")
    try:
        _import_diana_api()
    except Exception as exc:
        failures.append(f"DianaApi: {exc}")
    if failures:
        print("[Dependencies] Missing or unusable:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("[Dependencies] Policy deployment dependencies are available.")
    return 0


def run(args: argparse.Namespace) -> int:
    prepare_detr_vae_checkpoint()
    policy = load_policy(args.policy)
    if args.dry_run:
        observation = _dry_run_observation()
        parsed = parse_action(call_policy(policy, observation))
        summary = {
            side: {
                "joints_rad": values[0].tolist(),
                "hand_open": values[1],
            }
            for side, values in parsed.items()
        }
        print(f"[Dry-run] Parsed policy action: {summary}")
        return 0

    stop_event = threading.Event()
    arms: dict[str, PolicyArm] = {}
    hands: PolicyHands | None = None
    force_source: ForceSource | None = None
    camera_source: RealSenseCameraSource | None = None
    input_logger: PolicyInputLogger | None = None
    force_logger: ForceCsvLogger | None = None
    return_code = 0
    try:
        print(
            "[Run] Visual detr_vae.py policy: the model force input stays "
            "zeros."
        )
        if args.force_log:
            force_source = ForceSource(args, stop_event)
            force_source.start()
        if not args.no_camera:
            camera_source = RealSenseCameraSource(
                stop_event,
                args.camera_scale,
                args.realsense_serial,
                args.camera_timeout,
            )
            camera_source.start()
            if camera_source.wait_for_frame(args.camera_timeout) is None:
                raise RuntimeError("camera did not provide a frame before timeout")

        if args.skip_hands:
            print(
                "[Hands] Skipped: no hand ports will be opened or checked; "
                "16D hand observation placeholders are used."
            )
        else:
            hands = PolicyHands(args)
            hands.start(read_only=args.no_control)
        api = _import_diana_api()
        arms = {
            "right": PolicyArm(
                "right",
                args.right_arm_ip,
                api,
                args.max_joint_step_rad,
                1.0 / args.rate_hz,
                args.servo_ah_t,
                args.servo_gain,
                args.allow_limit_query_failure,
            ),
            "left": PolicyArm(
                "left",
                args.left_arm_ip,
                api,
                args.max_joint_step_rad,
                1.0 / args.rate_hz,
                args.servo_ah_t,
                args.servo_gain,
                args.allow_limit_query_failure,
            ),
        }
        # Both arms are read at the actual startup pose.  No preset pose is
        # commanded.  In normal mode the left arm is released only so the API
        # can servo-hold that exact startup pose; it never receives model data.
        arms["right"].connect(read_only=args.no_control)
        arms["left"].connect(read_only=args.no_control)
        left_startup_joints = arms["left"].joints.copy()
        if args.no_control:
            print("[Run] No-control mode: no arm/hand commands will be sent.")
        else:
            print(
                "[Run] No preset initial pose. Right arm follows model action[0:7]; "
                "left arm holds its measured startup pose. Measured force is logged "
                "only and is not a model input."
            )

        print(
            f"[Run] Policy inference active at {args.rate_hz:.1f} Hz. "
            + ("No control commands will be sent. " if args.no_control else "")
            + "Press Ctrl+C to stop."
        )
        if args.input_log:
            input_logger = PolicyInputLogger(
                args.input_log,
                camera_scale=args.camera_scale,
            )
            print(f"[Input-log] Recording policy inputs to {input_logger.path}")
        if args.force_log:
            force_logger = ForceCsvLogger(args.force_log)
            print(
                "[Force-log] Recording baseline-relative right-arm force to "
                f"{force_logger.path}. This CSV is not fed to the model."
            )
            _install_force_log_sigint(force_logger, stop_event)
        period = 1.0 / args.rate_hz
        next_tick = time.monotonic()
        start_time = next_tick
        previous_time = next_tick
        previous_hand: dict[str, float | None] = {side: None for side in SIDES}

        while not stop_event.is_set():
            now = time.monotonic()
            dt = max(now - previous_time, 1e-6)
            observation = build_observation(
                arms,
                hands,
                camera_source,
                now - start_time,
                previous_hand,
                dt,
            )
            log_row = None if input_logger is None else input_logger.append(observation)
            if force_logger is not None:
                # Read after the model observation is built so a sensor value
                # cannot replace the zeros passed to detr_vae.py.
                if force_source is None:
                    raise RuntimeError("force log requires an open right force sensor")
                if not np.array_equal(
                    observation["force"], np.zeros(POLICY_FORCE_DIM, dtype=np.float32)
                ):
                    raise RuntimeError("visual model force input must stay zero")
                force_logger.append(
                    observation["timestamp"],
                    force_source.snapshot(),
                )
            if args.print_joints:
                # These are the measured arm joint angles contained in the
                # observation passed to the policy, not the model output.
                qpos = _finite_vector(
                    "observation qpos", observation["qpos"], ACTION_DIM
                )
                print(
                    "[Policy input] "
                    f"right_arm_joints={np.array2string(qpos[0:7], precision=5)} rad "
                    f"right_hand={qpos[7]:.5f} "
                    f"left_arm_joints={np.array2string(qpos[8:15], precision=5)} rad "
                    f"left_hand={qpos[15]:.5f}",
                    flush=True,
                )
            action = parse_action(call_policy(policy, observation))
            if input_logger is not None:
                input_logger.set_raw_hand_action(
                    log_row,
                    getattr(policy, "last_raw_hand_action", None),
                )
                flat_action = np.concatenate(
                    [
                        action["right"][0],
                        np.asarray([float(action["right"][1])], dtype=np.float32),
                        action["left"][0],
                        np.asarray([float(action["left"][1])], dtype=np.float32),
                    ]
                ).astype(np.float32, copy=False)
                input_logger.set_action(log_row, flat_action)
            print(
                f"[Inference] t={observation['timestamp']:.3f}s "
                f"frame={observation['images'].get('frame_number', -1)} "
                f"right_hand={'open' if action['right'][1] else 'closed'} "
                f"left_hand={'open' if action['left'][1] else 'closed'} "
                f"right_joints={np.array2string(action['right'][0], precision=3)} "
                f"left_joints={np.array2string(action['left'][0], precision=3)}",
                flush=True,
            )
            if not args.no_control:
                # Final hardware action mask:
                #   right arm = model action[0:7]
                #   right hand = closed from startup, never model action[7]
                #   left arm = measured startup joints, never model action[8:15]
                #   left hand = untouched startup posture, never model action[15]
                arms["right"].command(action["right"][0])
                arms["left"].command(left_startup_joints)
                if hands is not None:
                    hands.apply_action(action)

            previous_time = now
            next_tick += period
            remaining = next_tick - time.monotonic()
            if remaining > 0.0:
                stop_event.wait(remaining)
            elif -remaining > period:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print("\n[Run] Ctrl+C received; saving force log.", flush=True)
        if force_logger is not None:
            try:
                force_logger.save(reason="Ctrl+C")
            except Exception as exc:
                print(f"[Force-log] save failed: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"[Run] Policy deployment failed: {exc}", file=sys.stderr)
        return_code = 1
    finally:
        stop_event.set()
        if input_logger is not None:
            try:
                input_logger.close()
            except Exception as exc:
                print(f"[Input-log] close failed: {exc}", file=sys.stderr)
        if force_logger is not None:
            try:
                force_logger.save(reason="shutdown")
                force_logger.close()
            except Exception as exc:
                print(f"[Force-log] close failed: {exc}", file=sys.stderr)
        for arm in reversed(list(arms.values())):
            try:
                arm.cleanup()
            except Exception as exc:
                print(f"[Arm] cleanup failed: {exc}", file=sys.stderr)
        if hands is not None:
            hands.stop()
        if force_source is not None:
            force_source.stop()
        if camera_source is not None:
            camera_source.stop()
    return return_code


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check_dependencies:
        return check_dependencies(args)
    try:
        return run(args)
    except (AttributeError, FileNotFoundError, ImportError, TypeError, ValueError) as exc:
        print(f"[Policy] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
