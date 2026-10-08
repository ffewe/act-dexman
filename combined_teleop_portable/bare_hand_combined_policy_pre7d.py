"""Real-time policy deployment for the combined Diana arms and robot hands.

The policy receives the same state tensors written by
``bare_hand_combined_teleop.py``'s HDF5 recorder:

    qpos:    (16,)  [right 7 joints, right hand-open, left 7 joints, left hand-open]
    qvel:    (16,)  joint angular velocity and binary hand-state velocity
    force:   (12,)  baseline-relative right/left force-torque values
    tactile: (2, 5, 16) raw hand taxels, side order right then left
    images:  overview_left/overview_right RGB arrays when a ZED is enabled

Additional measured hand angles, tactile aggregates, per-side dictionaries, and
the TCP poses are included in the observation mapping so a policy can consume
all available real recording data without reconstructing it from flat vectors.

The action may be the recorded flat ``qpos`` layout, or a mapping containing
``right`` and ``left`` entries with ``joints`` and ``hand_open`` fields. Arm
targets are sent with DianaApi.servoJ, whose joint units are radians. Hand
actions are binary: ``True``/``1``/``open`` releases the native grasp and
``False``/``0``/``close`` starts it.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

import bare_hand_combined_teleop as teleop
import connect2 as hand_driver


SCRIPT_DIR = Path(__file__).resolve().parent
SIDES = ("right", "left")
JOINT_COUNT = 7
ACTION_DIM = 16
HAND_ANGLE_COUNT = 6
TAXEL_COUNT = 80
DEFAULT_RATE_HZ = 30.0
DEFAULT_SERVO_GAIN = 300.0
DEFAULT_SERVO_AH_T = 0.04
DEFAULT_MAX_JOINT_STEP_RAD = 0.12
DEFAULT_FEEDBACK_TIMEOUT = 0.5
DEFAULT_CAMERA_TIMEOUT = 2.0
DEFAULT_RIGHT_ARM_IP = "192.168.11.61"
DEFAULT_LEFT_ARM_IP = "192.168.11.60"
DEFAULT_RIGHT_HAND_PORT = "COM8"
DEFAULT_LEFT_HAND_PORT = "COM9"


def _finite_vector(name, value, length):
    """Return a finite float vector with an exact length."""
    try:
        if callable(getattr(value, "detach", None)):
            value = value.detach().cpu().numpy()
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric vector of length {length}") from exc
    if array.size != length or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite numeric vector of length {length}")
    return array


def _binary_hand_state(value):
    """Normalize common policy outputs to the recorder's open/closed state."""
    if callable(getattr(value, "detach", None)):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"open", "opened", "yes", "true", "1"}:
            return True
        if normalized in {"close", "closed", "no", "false", "0"}:
            return False
        raise ValueError("hand_open must be open/close, yes/no, true/false, or 0/1")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if not math.isfinite(numeric) or numeric not in (0.0, 1.0):
            raise ValueError("numeric hand_open values must be exactly 0 or 1")
        return bool(numeric)
    raise ValueError("unsupported hand_open value")


def parse_action(action):
    """Convert supported policy action formats to ``{side: (joints, open)}``."""
    if isinstance(action, dict):
        if "qpos" in action or "action" in action:
            action = action.get("qpos", action.get("action"))
        elif all(side in action for side in SIDES):
            parsed = {}
            for side in SIDES:
                side_action = action[side]
                if not isinstance(side_action, dict):
                    raise ValueError(f"action[{side!r}] must be a mapping")
                joints = side_action.get("joints", side_action.get("joint_positions"))
                hand = side_action.get("hand_open", side_action.get("open"))
                if joints is None or hand is None:
                    raise ValueError(
                        f"action[{side!r}] requires 'joints' and 'hand_open'"
                    )
                parsed[side] = (_finite_vector(f"{side}.joints", joints, JOINT_COUNT),
                                _binary_hand_state(hand))
            return parsed
        flat_keys = {
            "right_joints", "left_joints", "right_hand_open", "left_hand_open"
        }
        if flat_keys.issubset(action):
            return {
                "right": (_finite_vector("right_joints", action["right_joints"], JOINT_COUNT),
                           _binary_hand_state(action["right_hand_open"])),
                "left": (_finite_vector("left_joints", action["left_joints"], JOINT_COUNT),
                          _binary_hand_state(action["left_hand_open"])),
            }
    flat = _finite_vector("action", action, ACTION_DIM)
    return {
        "right": (flat[0:JOINT_COUNT].copy(), _binary_hand_state(flat[7])),
        "left": (flat[8:15].copy(), _binary_hand_state(flat[15])),
    }


def _load_module_from_path(path):
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"policy file does not exist: {path}")
    module_name = f"deployed_policy_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load policy file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_policy(specification):
    """Load a policy from ``module[:symbol]`` or ``path.py[:symbol]``.

    Without an explicit symbol, ``load_policy()``, ``Policy``, ``predict``,
    then ``act`` are tried in that order. A policy object must expose one of
    ``predict(observation)`` or ``act(observation)`` (or be callable).
    """
    if not specification:
        raise ValueError("--policy is required (module[:symbol] or path.py[:symbol])")
    source = specification
    symbol = ""
    # A Windows drive letter is itself a colon. Prefer an existing .py path,
    # and only split a trailing :Symbol when the path before it exists.
    candidate, separator, candidate_symbol = specification.rpartition(":")
    if separator and Path(candidate).suffix.lower() == ".py" and Path(candidate).exists():
        source, symbol = candidate, candidate_symbol
    elif separator and not Path(specification).exists():
        source, symbol = specification.partition(":")
    module = _load_module_from_path(source) if Path(source).suffix.lower() == ".py" else importlib.import_module(source)
    if symbol:
        factory = getattr(module, symbol)
        policy = factory() if isinstance(factory, type) else factory
    elif callable(getattr(module, "load_policy", None)):
        policy = module.load_policy()
    elif callable(getattr(module, "Policy", None)):
        policy = module.Policy()
    elif callable(getattr(module, "predict", None)):
        policy = module.predict
    elif callable(getattr(module, "act", None)):
        policy = module.act
    else:
        raise AttributeError(
            "policy module must provide load_policy(), Policy, predict(), or act()"
        )
    if not (callable(policy) or callable(getattr(policy, "predict", None))
            or callable(getattr(policy, "act", None))):
        raise TypeError("loaded policy must be callable or expose predict()/act()")
    reset = getattr(policy, "reset", None)
    if callable(reset):
        reset()
    return policy


def call_policy(policy, observation):
    if callable(getattr(policy, "predict", None)):
        return policy.predict(observation)
    if callable(getattr(policy, "act", None)):
        return policy.act(observation)
    return policy(observation)


class LatestFrameSink:
    """Thread-safe sink receiving the same cropped frames as the recorder."""

    def __init__(self):
        self._condition = threading.Condition()
        self._left = None
        self._right = None
        self.frame_number = 0

    def append_image(self, frame_number, bgr_image):
        image = np.asarray(bgr_image)
        if image.ndim != 3 or image.shape[2] != 3 or image.shape[1] < 2:
            raise ValueError("camera frame must be an HxWx3 side-by-side image")
        midpoint = image.shape[1] // 2
        if image.shape[1] != midpoint * 2:
            raise ValueError("camera frame width must be even")
        left = image[:, :midpoint, ::-1].copy()
        right = image[:, midpoint:, ::-1].copy()
        with self._condition:
            self._left = left
            self._right = right
            self.frame_number = int(frame_number)
            self._condition.notify_all()

    def wait_for_frame(self, timeout):
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while self._left is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return self.snapshot()

    def snapshot(self):
        with self._condition:
            if self._left is None:
                return None
            return {
                "overview_left": self._left.copy(),
                "overview_right": self._right.copy(),
                "frame_number": self.frame_number,
            }


class PolicyHands:
    """Serial hand feedback plus binary native-force action output."""

    def __init__(self, args, sides=SIDES):
        self.args = args
        self.sides = tuple(sides)
        self.controllers = {}
        self.open_state = {side: True for side in self.sides}
        self.measured_angles = {side: None for side in self.sides}
        self.last_action = {side: None for side in self.sides}

    def start(self):
        ports = {"right": self.args.right_hand_port, "left": self.args.left_hand_port}
        try:
            for side in self.sides:
                controller = hand_driver.SerialHandController(
                    ports[side], side == "right", self.args.hand_baud
                )
                if not controller.connect():
                    raise RuntimeError(f"{side} hand connection failed on {ports[side]}")
                self.controllers[side] = controller
                self.set_open(side, True)
        except Exception:
            self.stop()
            raise
        print("[Hands] Policy hand feedback and binary actions ready.")

    def set_open(self, side, is_open):
        is_open = bool(is_open)
        if side not in self.controllers or self.last_action[side] == is_open:
            self.open_state[side] = is_open
            return
        controller = self.controllers[side]
        if is_open:
            if getattr(controller, "force_control_active", False):
                if not controller.stop_force_control():
                    raise RuntimeError(f"{side} hand rejected force release")
                controller.wait_for_force_control_idle(timeout=2.0)
            config = hand_driver.get_force_control_config(side == "right")
            controller.send_angles(list(config["initial_angles"]))
        else:
            config = hand_driver.get_force_control_config(side == "right")
            if not controller.configure_force_control(
                initial_angles=config["initial_angles"],
                maximum_angles=config["maximum_angles"],
                thresholds=getattr(self.args, f"{side}_native_force_threshold"),
                speed=getattr(self.args, f"{side}_native_force_speed"),
                enables=config["enables"],
            ) or not controller.start_force_control():
                raise RuntimeError(f"{side} hand rejected native force grasp")
        self.open_state[side] = is_open
        self.last_action[side] = is_open

    def apply_action(self, actions):
        for side in self.sides:
            self.set_open(side, actions[side][1])

    def feedback(self):
        values = {}
        for side, controller in self.controllers.items():
            controller.read_tactile()
            angles = controller.read_angles()
            if angles is None:
                raise RuntimeError(f"{side} hand angle feedback unavailable")
            angles = _finite_vector(f"{side} hand angles", angles, HAND_ANGLE_COUNT)
            tactile = hand_driver.get_shared_data()
            offset = 5 if side == "right" else 0
            aggregates = _finite_vector(f"{side} tactile aggregate", tactile[offset:offset + 5], 5)
            taxels = _finite_vector(
                f"{side} taxels", hand_driver.get_shared_taxels(side == "right"), TAXEL_COUNT
            )
            self.measured_angles[side] = angles.copy()
            values[side] = {
                "angles_deg": angles,
                "tactile_aggregate": aggregates,
                "taxels": taxels,
                "hand_open": float(self.open_state[side]),
            }
        return values

    def stop(self):
        for side, controller in list(self.controllers.items()):
            try:
                if getattr(controller, "force_control_active", False):
                    controller.stop_force_control()
                    controller.wait_for_force_control_idle(timeout=2.0)
                config = hand_driver.get_force_control_config(side == "right")
                controller.send_angles(list(config["initial_angles"]))
                controller.close()
            except Exception as exc:
                print(f"[Hands] {side} cleanup failed: {exc}", file=sys.stderr)
        self.controllers.clear()


@dataclass
class PolicyArm:
    side: str
    ip: str
    api: object
    max_joint_step_rad: float
    servo_t: float
    servo_ah_t: float
    servo_gain: float
    allow_limit_query_failure: bool = False

    def __post_init__(self):
        self.joint_count = JOINT_COUNT
        self.joints = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.velocities = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.tcp_pose = np.zeros(6, dtype=np.float64)
        self.lower = np.full(JOINT_COUNT, -math.pi, dtype=np.float64)
        self.upper = np.full(JOINT_COUNT, math.pi, dtype=np.float64)
        self.connected = False
        self.servo_failures = 0

    def connect(self):
        if not self.api.initSrv((self.ip, 0, 0, 0, 0, 0)):
            raise RuntimeError(f"{self.side} arm initSrv failed at {self.ip}")
        self.connected = True
        try:
            count = int(self.api.getJointCount(ipAddress=self.ip))
            if count != JOINT_COUNT:
                raise RuntimeError(f"{self.side} arm reports {count} joints, expected 7")
            lower = [0.0] * JOINT_COUNT
            upper = [0.0] * JOINT_COUNT
            if not self.api.getJointsPositionRange(lower, upper, ipAddress=self.ip):
                raise RuntimeError("getJointsPositionRange failed")
            self.lower = _finite_vector(f"{self.side} lower joint limits", lower, JOINT_COUNT)
            self.upper = _finite_vector(f"{self.side} upper joint limits", upper, JOINT_COUNT)
            if np.any(self.lower >= self.upper):
                raise RuntimeError(f"{self.side} joint limits are invalid")
        except Exception:
            if not self.allow_limit_query_failure:
                self.cleanup()
                raise
            print(f"[Arm] {self.side} limit query failed; using +/-pi fallback.", file=sys.stderr)
        if callable(getattr(self.api, "releaseBrake", None)) and not self.api.releaseBrake(self.ip):
            raise RuntimeError(f"{self.side} arm releaseBrake failed")
        self.feedback()
        print(f"[Arm] {self.side.upper()} policy arm ready at {self.ip}.")

    def feedback(self):
        joints = [0.0] * JOINT_COUNT
        velocities = [0.0] * JOINT_COUNT
        tcp_pose = [0.0] * 6
        if not self.api.getJointPos(joints, ipAddress=self.ip):
            raise RuntimeError(f"{self.side} getJointPos failed")
        if not self.api.getJointAngularVel(velocities, ipAddress=self.ip):
            raise RuntimeError(f"{self.side} getJointAngularVel failed")
        if not self.api.getTcpPos(tcp_pose, ipAddress=self.ip):
            raise RuntimeError(f"{self.side} getTcpPos failed")
        self.joints = _finite_vector(f"{self.side} joints", joints, JOINT_COUNT)
        self.velocities = _finite_vector(f"{self.side} joint velocities", velocities, JOINT_COUNT)
        self.tcp_pose = _finite_vector(f"{self.side} TCP pose", tcp_pose, 6)

    def command(self, requested):
        requested = _finite_vector(f"{self.side} action joints", requested, JOINT_COUNT)
        target = np.clip(requested, self.lower, self.upper)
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
            self.servo_failures += 1
            raise RuntimeError(f"{self.side} servoJ rejected action ({self.servo_failures})")
        self.servo_failures = 0

    def cleanup(self):
        if not self.connected:
            return
        try:
            self.api.stop(self.ip)
        finally:
            try:
                if callable(getattr(self.api, "holdBrake", None)):
                    self.api.holdBrake(self.ip)
            finally:
                self.api.destroySrv(self.ip)
                self.connected = False


class ForceSource:
    def __init__(self, args, stop_event):
        self.args = args
        self.reader = teleop.DualM4313M1AReader(
            args.force_torque_port,
            args.left_force_torque_port,
            args.force_torque_baud,
            stop_event,
            stale_after=args.force_torque_timeout,
        )
        self.baseline = None

    def start(self):
        self.reader.start()
        if not self.reader.wait_until_ready(self.args.feedback_timeout):
            raise RuntimeError("force-torque sensors did not provide fresh frames")
        self.baseline = np.asarray(self.reader.snapshot(), dtype=np.float64)

    def snapshot(self):
        values = self.reader.snapshot()
        if values is None:
            raise RuntimeError("force-torque feedback unavailable")
        values = _finite_vector("force-torque feedback", values, 12)
        if self.baseline is None:
            self.baseline = values.copy()
        return values - self.baseline

    def stop(self):
        self.reader.stop()


def build_observation(arms, hands, force_source, camera_sink, elapsed, previous_hand, dt):
    hand_values = hands.feedback()
    side_values = {}
    qpos = []
    qvel = []
    tactile = np.zeros((2, 5, 16), dtype=np.float32)
    for index, side in enumerate(SIDES):
        arm = arms[side]
        arm.feedback()
        hand = hand_values[side]
        hand_state = float(hand["hand_open"])
        hand_velocity = 0.0 if previous_hand[side] is None else (hand_state - previous_hand[side]) / max(dt, 1e-6)
        qpos.extend(arm.joints.tolist() + [hand_state])
        qvel.extend(arm.velocities.tolist() + [hand_velocity])
        tactile[index] = hand["taxels"].reshape(5, 16)
        side_values[side] = {
            "joints": arm.joints.copy(),
            "joint_velocities": arm.velocities.copy(),
            "tcp_pose": arm.tcp_pose.copy(),
            **{key: value.copy() if isinstance(value, np.ndarray) else value for key, value in hand.items()},
        }
        previous_hand[side] = hand_state
    images = camera_sink.snapshot() if camera_sink is not None else None
    if images is None:
        images = {"overview_left": None, "overview_right": None, "frame_number": -1}
    force = force_source.snapshot() if force_source is not None else np.zeros(12, dtype=np.float64)
    return {
        "qpos": np.asarray(qpos, dtype=np.float32),
        "qvel": np.asarray(qvel, dtype=np.float32),
        "force": np.asarray(force, dtype=np.float32),
        "tactile": tactile,
        "images": images,
        "timestamp": float(elapsed),
        "sides": side_values,
        "hand_angles_deg": {side: side_values[side]["angles_deg"] for side in SIDES},
        "hand_tactile_aggregate": {side: side_values[side]["tactile_aggregate"] for side in SIDES},
        "hand_taxels": {side: side_values[side]["taxels"] for side in SIDES},
        "arm_joints": {side: side_values[side]["joints"] for side in SIDES},
        "arm_joint_velocities": {side: side_values[side]["joint_velocities"] for side in SIDES},
        "tcp_pose": {side: side_values[side]["tcp_pose"] for side in SIDES},
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Deploy a real-time policy on both Diana arms and robot hands.")
    parser.add_argument("--policy", help="policy module[:symbol] or Python file[:symbol]")
    parser.add_argument("--rate-hz", type=float, default=DEFAULT_RATE_HZ)
    parser.add_argument("--right-arm-ip", default=DEFAULT_RIGHT_ARM_IP)
    parser.add_argument("--left-arm-ip", default=DEFAULT_LEFT_ARM_IP)
    parser.add_argument("--right-hand-port", default=DEFAULT_RIGHT_HAND_PORT)
    parser.add_argument("--left-hand-port", default=DEFAULT_LEFT_HAND_PORT)
    parser.add_argument("--hand-baud", type=int, default=115200)
    parser.add_argument("--force-torque-port", default="COM4")
    parser.add_argument("--left-force-torque-port", default="COM6")
    parser.add_argument("--force-torque-baud", type=int, default=230400)
    parser.add_argument("--force-torque-timeout", type=float, default=0.5)
    parser.add_argument("--feedback-timeout", type=float, default=DEFAULT_FEEDBACK_TIMEOUT)
    parser.add_argument("--camera-port", type=int, default=base_camera_port())
    parser.add_argument("--camera-timeout", type=float, default=DEFAULT_CAMERA_TIMEOUT)
    parser.add_argument("--no-camera", action="store_true", help="do not start the ZED; image values are None")
    parser.add_argument("--no-force-torque", action="store_true", help="use zero force values")
    parser.add_argument("--allow-limit-query-failure", action="store_true")
    parser.add_argument("--max-joint-step-rad", type=float, default=DEFAULT_MAX_JOINT_STEP_RAD)
    parser.add_argument("--servo-ah-t", type=float, default=DEFAULT_SERVO_AH_T)
    parser.add_argument("--servo-gain", type=float, default=DEFAULT_SERVO_GAIN)
    parser.add_argument("--dry-run", action="store_true", help="validate policy loading and action parsing without hardware")
    parser.add_argument("--check-dependencies", action="store_true")
    for side in SIDES:
        config = hand_driver.get_force_control_config(side == "right")
        parser.add_argument(f"--{side}-native-force-threshold", nargs=5, type=int, default=config["thresholds"])
        parser.add_argument(f"--{side}-native-force-speed", nargs=6, type=int, default=config["speeds"])
    args = parser.parse_args(argv)
    if args.rate_hz <= 0 or args.hand_baud <= 0 or args.force_torque_baud <= 0:
        parser.error("rates and baud values must be greater than zero")
    if args.feedback_timeout <= 0 or args.force_torque_timeout <= 0 or args.camera_timeout <= 0:
        parser.error("timeouts must be greater than zero")
    if args.max_joint_step_rad < 0 or not 0.03 <= args.servo_ah_t <= 0.2:
        parser.error("--max-joint-step-rad must be non-negative and --servo-ah-t must be 0.03..0.2")
    for side in SIDES:
        threshold = getattr(args, f"{side}_native_force_threshold")
        speed = getattr(args, f"{side}_native_force_speed")
        if len(threshold) != 5 or any(not 20 <= value <= 1000 for value in threshold):
            parser.error(f"--{side}-native-force-threshold values must be 20..1000")
        if len(speed) != 6 or any(not 20 <= value <= 200 for value in speed):
            parser.error(f"--{side}-native-force-speed values must be 20..200")
    return args


def base_camera_port():
    return int(getattr(teleop.base, "DEFAULT_CAMERA_PORT", 5000))


def check_dependencies():
    checks = ["numpy", "serial", "h5py", "cv2"]
    failures = 0
    for name in checks:
        try:
            module = importlib.import_module(name)
            print(f"[OK] {name}: {getattr(module, '__version__', 'available')}")
        except Exception as exc:
            failures += 1
            print(f"[MISSING] {name}: {exc}")
    native_name = "DianaApi.dll" if os.name == "nt" else "libDianaApi.so"
    for path in (SCRIPT_DIR / "bin" / "DianaApi.py", SCRIPT_DIR / "bin" / native_name):
        if path.exists():
            print(f"[OK] {path.relative_to(SCRIPT_DIR)}")
        else:
            failures += 1
            print(f"[MISSING] {path}")
    try:
        importlib.import_module("pyzed.sl")
        print("[OK] pyzed.sl")
    except Exception as exc:
        print(f"[WARN] pyzed.sl: {exc}")
    return failures


def run(args):
    policy = load_policy(args.policy)
    if args.dry_run:
        sample = {"qpos": np.zeros(ACTION_DIM, dtype=np.float32), "qvel": np.zeros(ACTION_DIM, dtype=np.float32),
                  "force": np.zeros(12, dtype=np.float32), "tactile": np.zeros((2, 5, 16), dtype=np.float32),
                  "images": {"overview_left": None, "overview_right": None, "frame_number": -1}, "timestamp": 0.0,
                  "sides": {}, "hand_angles_deg": {}, "hand_tactile_aggregate": {}, "hand_taxels": {}}
        print(f"[Dry-run] Parsed policy action: {parse_action(call_policy(policy, sample))}")
        return 0

    stop_event = threading.Event()
    arms = {}
    hands = PolicyHands(args)
    force_source = None
    camera_sink = None
    camera = None
    api = None
    previous_hand = {side: None for side in SIDES}
    return_code = 0
    try:
        if not args.no_force_torque:
            force_source = ForceSource(args, stop_event)
            force_source.start()
        if not args.no_camera:
            camera_sink = LatestFrameSink()
            camera = teleop.Zed720CameraStreamer(
                args.camera_port,
                stop_event,
                jpeg_quality=90,
                frame_sink=camera_sink,
                record_image_scale=0.5,
            )
            camera.start()
            if camera_sink.wait_for_frame(args.camera_timeout) is None:
                raise RuntimeError("camera did not provide a frame before timeout")
        hands.start()
        api = teleop.base.import_arm_module()
        teleop.base.install_error_poll_compat(api)
        arms = {
            "right": PolicyArm("right", args.right_arm_ip, api.DianaApi, args.max_joint_step_rad,
                                1.0 / args.rate_hz, args.servo_ah_t, args.servo_gain,
                                args.allow_limit_query_failure),
            "left": PolicyArm("left", args.left_arm_ip, api.DianaApi, args.max_joint_step_rad,
                               1.0 / args.rate_hz, args.servo_ah_t, args.servo_gain,
                               args.allow_limit_query_failure),
        }
        for arm in arms.values():
            arm.connect()
        print(f"[Run] Policy deployment active at {args.rate_hz:.1f} Hz. Press Ctrl+C to stop.")
        period = 1.0 / args.rate_hz
        next_tick = time.monotonic()
        start_time = next_tick
        step = 0
        while not stop_event.is_set():
            now = time.monotonic()
            dt = period if step == 0 else max(now - (next_tick - period), 1e-6)
            observation = build_observation(arms, hands, force_source, camera_sink, now - start_time,
                                             previous_hand, dt)
            action = parse_action(call_policy(policy, observation))
            for side in SIDES:
                arms[side].command(action[side][0])
            hands.apply_action(action)
            step += 1
            next_tick += period
            remaining = next_tick - time.monotonic()
            if remaining > 0:
                stop_event.wait(remaining)
            elif -remaining > period:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print("\n[Run] Ctrl+C received; shutting down.")
    except Exception as exc:
        print(f"[Run] Policy deployment failed: {exc}", file=sys.stderr)
        return_code = 1
    finally:
        stop_event.set()
        for arm in reversed(list(arms.values())):
            try:
                arm.cleanup()
            except Exception as exc:
                print(f"[Arm] cleanup failed: {exc}", file=sys.stderr)
        hands.stop()
        if force_source is not None:
            force_source.stop()
        if camera is not None:
            camera.stop()
    return return_code


def main(argv=None):
    args = parse_args(argv)
    if args.check_dependencies:
        return 1 if check_dependencies() else 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
