"""Real-time policy deployment for the combined Diana arms and robot hands.

The policy receives the same state tensors written by
``bare_hand_combined_teleop.py``'s HDF5 recorder:

    qpos:    (16,)  [right 7 joints, right hand-closure, left 7 joints, left hand-closure]
    qvel:    (16,)  joint angular velocity and continuous hand-closure velocity
    contact_force: (12,) left then right gravity-compensated force-torque values
    tactile: (2, 5, 16) raw hand taxels, side order right then left
    images:  overview_left/overview_right RGB arrays when a ZED is enabled

Additional measured hand angles, tactile aggregates, per-side dictionaries, and
the TCP poses are included in the observation mapping so a policy can consume
all available real recording data without reconstructing it from flat vectors.

The action may be the recorded flat ``qpos`` layout, or a mapping containing
``right`` and ``left`` entries with ``joints`` and ``hand_open`` fields. Arm
targets are sent with DianaApi.servoJ, whose joint units are radians. Hand
hand action dimensions are continuous values in ``[0, 1]`` and are mapped
through ``controller_hand_grasp.yaml`` to DexH13 active joint targets.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import subprocess
import importlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import threading
import tempfile
import time
from dataclasses import dataclass

import numpy as np

if __package__:
    from . import act_home
else:
    import act_home

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

# Reuse the tested DexH13 mapping and gravity-compensation implementation.
DEXMAN_LEROBOT_ROOT = Path(os.environ.get("DEXMAN_LEROBOT_ROOT", Path.home() / "Dexman_Lerobot"))
for _pkg in ("lerobot_teleoperator_quest", "lerobot_robot_dexh13"):
    _pkg_root = DEXMAN_LEROBOT_ROOT / "packages" / _pkg
    if str(_pkg_root) not in sys.path:
        sys.path.insert(0, str(_pkg_root))
def _load_local_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

_quest = DEXMAN_LEROBOT_ROOT / "packages/lerobot_teleoperator_quest/lerobot_teleoperator_quest"
def _quest_module(folder, filename):
    path = _quest / folder / filename
    return path if path.exists() else _quest / "alignment" / filename

_controller_hand = _load_local_module(
    "dexman_controller_hand_mapping",
    _quest_module("motion", "controller_hand.py"),
)
ControllerHandGraspConfig = _controller_hand.ControllerHandGraspConfig
_hand_mapping = _load_local_module(
    "dexman_hand_mapping",
    DEXMAN_LEROBOT_ROOT / "packages/lerobot_robot_dexh13/lerobot_robot_dexh13/hand_mapping.py",
)
ACTIVE_LOGICAL_INDICES = _hand_mapping.ACTIVE_LOGICAL_INDICES


SCRIPT_DIR = Path(__file__).resolve().parent
SIDES = ("right", "left")
FORCE_SIDES = ("left", "right")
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
DEFAULT_RIGHT_HAND_PORT = "/dev/paxini/RIGHT"
DEFAULT_LEFT_HAND_PORT = "/dev/paxini/LEFT"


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


def _continuous_hand_value(value):
    """Normalize a policy hand output to a finite continuous value in [0, 1]."""
    if callable(getattr(value, "detach", None)):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)
        if value.size != 1:
            raise ValueError("hand openness must be a scalar")
        value = value[0]
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"open", "opened", "yes", "true"}:
            return 1.0
        if normalized in {"close", "closed", "no", "false"}:
            return 0.0
        value = float(value)
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("hand openness must be finite")
    return float(np.clip(numeric, 0.0, 1.0))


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
                                _continuous_hand_value(hand))
            return parsed
        flat_keys = {
            "right_joints", "left_joints", "right_hand_open", "left_hand_open"
        }
        if flat_keys.issubset(action):
            return {
                "right": (_finite_vector("right_joints", action["right_joints"], JOINT_COUNT),
                           _continuous_hand_value(action["right_hand_open"])),
                "left": (_finite_vector("left_joints", action["left_joints"], JOINT_COUNT),
                          _continuous_hand_value(action["left_hand_open"])),
            }
    flat = _finite_vector("action", action, ACTION_DIM)
    return {
        "right": (flat[0:JOINT_COUNT].copy(), _continuous_hand_value(flat[7])),
        "left": (flat[8:15].copy(), _continuous_hand_value(flat[15])),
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


def load_policy(specification, model_type=None):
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
        policy = module.load_policy() if model_type is None else module.load_policy(model_type=model_type)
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
    """Thread-safe sink receiving the full stereo frames for ACT."""

    def __init__(self, timeout=DEFAULT_CAMERA_TIMEOUT):
        self.timeout = timeout
        self._condition = threading.Condition()
        self._left = None
        self._right = None
        self.frame_number = 0
        self._received_at = None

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
            if self._left is not None and frame_number <= self.frame_number:
                return
            self._left = left
            self._right = right
            self.frame_number = int(frame_number)
            self._received_at = time.monotonic()
            self._condition.notify_all()

    def wait_for_frame(self, timeout, after=-1):
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while self._left is None or self.frame_number <= after:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return self.snapshot()

    def snapshot(self):
        with self._condition:
            if self._left is None:
                return None
            if time.monotonic() - self._received_at > self.timeout:
                raise RuntimeError("ZED camera frame timed out")
            return {
                "overview_left": self._left.copy(),
                "overview_right": self._right.copy(),
                "frame_number": self.frame_number,
            }


class ReadOnlyHand:
    """Drain the native read-only observer continuously, including during ACT queries."""

    def __init__(self, side, port, timeout):
        self.side = side
        self.port = port
        self.timeout = timeout
        self.ready = threading.Event()
        self.sample = None
        self.error = None
        binary = DEXMAN_LEROBOT_ROOT / "packages/lerobot_robot_dexh13/native/build/dexh13_observer"
        self.process = subprocess.Popen(
            [str(binary), "--side", side, "--port", port, "--period-ms", "30"],
            stdout=subprocess.PIPE, text=True, errors="replace")
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue  # SDK startup messages
                if not isinstance(msg, dict) or "protocol" not in msg:
                    continue
                if msg["protocol"] != "dexh13-observer-v2":
                    raise RuntimeError("unexpected observer protocol")
                if msg.get("kind") == "error":
                    raise RuntimeError(msg.get("error", "SDK error"))
                if msg.get("kind") != "sample":
                    continue
                if msg.get("side") != self.side or msg.get("mock") is not False:
                    raise RuntimeError("wrong hand identity or simulated data")
                if msg.get("connected") is not True or msg.get("fault") is not False:
                    raise RuntimeError("hand disconnected or faulted")
                q = _finite_vector("measured hand joints", msg["joint_rad"], 16)
                self.sample = (msg["joint_query_end_ns"], q)
                self.ready.set()
            raise RuntimeError("observer exited")
        except Exception as exc:
            self.error = exc
            self.ready.set()

    def status(self):
        label = f"{self.side} DexH13 observer ({self.port})"
        if not self.ready.wait(max(5.0, self.timeout)):
            raise TimeoutError(f"{label}: no initial joint feedback")
        if self.error is not None:
            raise RuntimeError(f"{label}: {self.error}") from self.error
        timestamp, q = self.sample
        if not 0 <= time.monotonic_ns() - timestamp <= self.timeout * 1e9:
            raise TimeoutError(f"{label}: stale feedback")
        return {"state": {"logical_radian": q}}

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=1)
        self.process.stdout.close()


class PolicyHands:
    """DexH13 bridge feedback and continuous 0..1 grasp commands."""

    def __init__(self, args, sides=SIDES):
        self.args = args
        self.sides = tuple(sides)
        self.mapping = ControllerHandGraspConfig.load(Path(args.hand_grasp_config))
        self.active_indices = np.asarray(ACTIVE_LOGICAL_INDICES, dtype=int)
        self.active_names = _hand_mapping.ACTIVE_JOINT_NAMES
        self.sample_ns = {}
        self.clients = {}
        self.bridges = {}
        self.socket_dir = None
        self.enabled_here = set()
        self.open_state = {side: 1.0 for side in self.sides}
        self.logical = {}
        self.measured_active = {side: None for side in self.sides}
        self.last_action = {side: None for side in self.sides}

    def _spawn_bridges(self):
        binary = DEXMAN_LEROBOT_ROOT / "packages/lerobot_robot_dexh13/native/build/dexh13_teleop_bridge"
        if not binary.is_file():
            raise FileNotFoundError(binary)
        self.socket_dir = tempfile.TemporaryDirectory(prefix="act-hands-", dir="/tmp")
        sockets = {}
        for side in self.sides:
            port = getattr(self.args, f"{side}_hand_port")
            sockets[side] = str(Path(self.socket_dir.name) / f"{side}.sock")
            print(f"[Hands] Starting {side} bridge on {port}", flush=True)
            self.bridges[side] = subprocess.Popen(
                [str(binary), "--side", side, "--port", port, "--socket", sockets[side]])
        return sockets

    def _connect_bridge(self, side, path):
        from lerobot_robot_dexh13.motion_client import MotionHandClient
        client = MotionHandClient(path, timeout_s=self.args.hand_timeout)
        self.clients[side] = client
        deadline = time.monotonic() + 20
        while True:
            if side in self.bridges and self.bridges[side].poll() is not None:
                raise RuntimeError(f"{side} bridge exited. Check port ownership, power and SDK output.")
            try:
                client.connect()
                break
            except (FileNotFoundError, ConnectionRefusedError) as exc:
                if side not in self.bridges or client.last_request is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"{side} DexH13 socket {path}: {exc}") from exc
                time.sleep(.02)
        state = client.status()["state"]
        if state.get("hand_type") != side or not state.get("connected") or state.get("fault"):
            raise RuntimeError(f"{side} hand identity, connection or fault check failed")
        if state.get("owner_watchdog_latched") or not state.get("joint_state_valid"):
            raise RuntimeError(f"{side} invalid hand feedback. Check power-on initialization in Dexman.")
        _finite_vector(f"{side} measured joints", state.get("logical_radian"), 16)
        if bool(state.get("motor_enabled")) != (side not in self.bridges):
            raise RuntimeError(f"{side} expected disabled local bridge or enabled external bridge")

    def enable_owned(self):
        if not self.bridges:
            return
        if not self.args.enable_hands or self.args.no_control or self.args.check_hands:
            raise RuntimeError("Motor enable was not requested")
        for side, client in self.clients.items():
            def refresh_peer():
                for peer in self.enabled_here:
                    self.clients[peer].heartbeat()
            with client.setup_wait(self.args.hand_timeout, on_wait=refresh_peer):
                state = client.enable(confirmed=True, adopt_initialized=True)["state"]
            if not state.get("motor_enabled") or state.get("fault") or state.get("mode") != "hold":
                raise RuntimeError(f"{side} failed to enter enabled HOLD")
            self.enabled_here.add(side)
        print("[Hands] Both local bridges enabled in HOLD.")

    def start(self):
        sockets = {side: getattr(self.args, f"{side}_hand_socket") for side in self.sides}
        if self.args.no_control and not any(sockets.values()):
            try:
                for side in self.sides:
                    port = getattr(self.args, f"{side}_hand_port")
                    self.clients[side] = ReadOnlyHand(side, port, self.args.hand_timeout)
                for side in self.sides:
                    self._active_from_status(side)
            except Exception:
                self.stop()
                raise
            print("[Hands] Read-only DexH13 joint feedback ready.")
            return
        try:
            if not any(sockets.values()):
                sockets = self._spawn_bridges()
            for side in self.sides:
                self._connect_bridge(side, sockets[side])
        except BaseException:
            self.stop()
            raise
        print("[Hands] DexH13 bridge feedback ready.", flush=True)

    def _active_from_status(self, side):
        state = self.clients[side].status().get("state", {})
        logical = np.asarray(state.get("logical_radian", []), dtype=np.float64)
        if logical.shape != (16,) or not np.isfinite(logical).all():
            raise RuntimeError(f"{side} DexH13 bridge returned invalid logical_radian")
        require_enabled = side not in self.bridges or side in self.enabled_here
        if not self.args.no_control and (not state.get("connected") or state.get("fault")
                or state.get("owner_watchdog_latched") or not state.get("joint_state_valid")
                or bool(state.get("motor_enabled")) != require_enabled):
            fields = ("connected", "initialized", "motor_enabled", "mode", "fault",
                      "fault_codes", "owner_watchdog_latched", "joint_state_valid", "last_command_age_ms")
            diagnostic = {key: state.get(key) for key in fields}
            raise RuntimeError(f"{side} hand bridge lost readiness: {diagnostic}")
        self.sample_ns[side] = state.get("state_query_end_ns", 0)
        self.logical[side] = logical.copy()
        return logical[np.asarray(ACTIVE_LOGICAL_INDICES, dtype=int)]

    def apply_action(self, actions):
        for side in self.sides:
            openness = _continuous_hand_value(actions[side][1])
            # ACT predicts closure after the controller trigger deadzone.
            target, _logical = self.mapping.profiles[side].map_trigger(openness, deadzone=0.0)
            try:
                self.clients[side].command(target)
            except Exception as exc:
                raise RuntimeError(f"{side} hand command failed: {exc}") from exc
            self.open_state[side] = openness
            self.last_action[side] = openness

    def feedback(self):
        values = {}
        for side in self.sides:
            active = self._active_from_status(side)
            profile = self.mapping.profiles[side]
            delta = profile.close_active_rad - profile.open_active_rad
            # Match data_process/add_hand_closure_feature.py.
            moving = delta != 0
            if not moving.any():
                raise ValueError(f"{side} grasp profile has no moving joints")
            fractions = (active - profile.open_active_rad)[moving] / delta[moving]
            openness = float(np.clip(fractions, 0.0, 1.0).mean())
            self.measured_active[side] = active.copy()
            values[side] = {
                "angles_deg": np.degrees(active),
                "tactile_aggregate": np.zeros(5, dtype=np.float32),
                "taxels": np.zeros(TAXEL_COUNT, dtype=np.float32),
                "hand_open": openness,
                "active_rad": active.copy(),
                "sample_ns": self.sample_ns[side],
                "home_active_rad": profile.open_active_rad.copy(),
                "logical_rad": self.logical[side],
            }
            self.open_state[side] = openness
        return values

    def stop(self):
        for side, client in list(self.clients.items()):
            if side in self.bridges:
                if side in self.enabled_here:
                    try:
                        client.disable()
                    except Exception as exc:
                        print(f"[Hands] {side} disable failed: {exc}", file=sys.stderr)
            elif not self.args.no_control:
                try:
                    client.hold()
                except Exception:
                    pass
            try:
                client.close()
            except Exception:
                pass
        self.clients.clear()
        self.enabled_here.clear()
        for process in self.bridges.values():
            if process.poll() is None:
                process.terminate()
        for process in self.bridges.values():
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print("[Hands] Native bridge still shutting down", file=sys.stderr)
                process.wait()
        self.bridges.clear()
        if self.socket_dir is not None:
            self.socket_dir.cleanup()
            self.socket_dir = None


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
    no_control: bool = False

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
        if not self.no_control and callable(getattr(self.api, "releaseBrake", None)) and not self.api.releaseBrake(self.ip):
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

    def command(self, requested, *, servo_t=None):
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
            t=self.servo_t if servo_t is None else servo_t,
            ah_t=self.servo_ah_t,
            gain=self.servo_gain,
            ipAddress=self.ip,
        )
        if not result:
            self.servo_failures += 1
            raise RuntimeError(f"{self.side} servoJ rejected action ({self.servo_failures})")
        self.servo_failures = 0

    def cleanup(self):
        if not self.connected:
            return
        if self.no_control:
            self.api.destroySrv(self.ip)
            self.connected = False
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
    """Read left/right SRI sensors and return gravity-compensated 12D wrench."""

    def __init__(self, args, stop_event):
        self.args = args
        package = _quest_module("runtime", "sri_ft.py").parent.name
        _sri_ft = importlib.import_module(f"lerobot_teleoperator_quest.{package}.sri_ft")
        scene = DEXMAN_LEROBOT_ROOT / "models/mujoco_dexh13/mink_scene.xml"
        self.fk = _sri_ft.SensorFkEvaluator(scene)
        cal_dir = DEXMAN_LEROBOT_ROOT / "configs" / "sri_ft"
        self.sensors = {}
        for side, port in (("left", args.left_force_torque_port), ("right", args.force_torque_port)):
            config = _sri_ft.SriFtConfig(
                side=side,
                port=port,
                baudrate=args.force_torque_baud,
                frame_id=f"{side}_sensor_link",
                calibration_file=cal_dir / f"{side}_sensor_link.yaml",
            )
            self.sensors[side] = _sri_ft.SriFtSensor(config, fk=self.fk)
        self.stop_event = stop_event
        self.baseline = None

    def start(self):
        try:
            for sensor in self.sensors.values():
                sensor.start()
            deadline = time.monotonic() + self.args.force_torque_timeout
            while time.monotonic() < deadline:
                if all(sensor.reading()["packet_valid"] for sensor in self.sensors.values()):
                    return
                time.sleep(0.02)
            raise RuntimeError("force-torque sensors did not provide fresh frames")
        except Exception:
            self.stop()
            raise

    def snapshot(self, arm_joints):
        values = []
        for side in FORCE_SIDES:
            reading = self.sensors[side].reading(q_arm=arm_joints[side].joints)
            if not reading["compensated_valid"]:
                raise RuntimeError(f"{side} gravity-compensated force is unavailable")
            values.extend(np.asarray(reading["wrench_compensated"], dtype=np.float32).tolist())
        result = _finite_vector("gravity-compensated contact_force", values, 12).astype(np.float32)
        return result

    def stop(self):
        for sensor in self.sensors.values():
            try:
                sensor.close()
            except Exception:
                pass


def _prepare_act_color(image):
    """Convert the ZED RGB view to the ACT training shape 480x640 with letterbox."""
    image = np.asarray(image, dtype=np.uint8)
    if image.shape == (480, 640, 3):
        return image.copy()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"ZED RGB image must be HxWx3, got {image.shape}")
    import cv2
    height, width = image.shape[:2]
    scale = min(640.0 / width, 480.0 / height)
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    top = (480 - resized.shape[0]) // 2
    left = (640 - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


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
        images = {"color": np.zeros((480, 640, 3), dtype=np.uint8), "overview_left": None, "overview_right": None, "frame_number": -1}
    else:
        color = images.get("overview_left")
        if color is not None:
            images["color"] = _prepare_act_color(color)
    force = force_source.snapshot(arms) if force_source is not None else np.zeros(12, dtype=np.float32)
    return {
        "qpos": np.asarray(qpos, dtype=np.float32),
        "qvel": np.asarray(qvel, dtype=np.float32),
        "contact_force": np.asarray(force, dtype=np.float32),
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
    parser.add_argument("--model-type", choices=("auto", "ft", "visual"), help="16D ACT architecture (default: infer from checkpoint)")
    parser.add_argument("--policy", help="policy module[:symbol] or Python file[:symbol]")
    parser.add_argument("--enable-hands", action="store_true",
                        help="confirm both hands initialized this power cycle and enable local bridges for live")
    parser.add_argument("--check-hands", action="store_true",
                        help="check native hand bridges without enabling motors or connecting arms")
    parser.add_argument("--workspace-clear", action="store_true",
                        help="authorize live startup Home after confirming a clear path and empty hands; live will open both hands")
    parser.add_argument("--home-timeout", type=float, default=30.0, help="startup Home deadline in seconds")
    parser.add_argument("--no-control", action="store_true", help="read feedback and predict without sending arm, brake or hand commands")
    parser.add_argument("--print", dest="print_joints", action="store_true", help="print measured qpos and predicted targets")
    parser.add_argument("--print-every", type=int, default=1, help="print every N control steps with --print")
    parser.add_argument("--max-steps", type=int, help="exit after N control steps")
    act = parser.add_argument_group("ACT options overriding ACT_* environment variables")
    for option, kind in (("ckpt-dir", str), ("ckpt-name", str), ("task-name", str),
                         ("chunk-size", int), ("kl-weight", float), ("hidden-dim", int),
                         ("dim-feedforward", int), ("device", str), ("temporal-k", float),
                         ("query-frequency", int)):
        act.add_argument("--" + option, dest="act_" + option.replace("-", "_"), type=kind)
    act.add_argument("--temporal-agg", dest="act_temporal_agg", action=argparse.BooleanOptionalAction)
    parser.add_argument("--rate-hz", type=float, default=DEFAULT_RATE_HZ)
    parser.add_argument("--right-arm-ip", default=DEFAULT_RIGHT_ARM_IP)
    parser.add_argument("--left-arm-ip", default=DEFAULT_LEFT_ARM_IP)
    parser.add_argument("--right-hand-port", default=DEFAULT_RIGHT_HAND_PORT, help="DexH13 serial device for local bridge or observation")
    parser.add_argument("--left-hand-port", default=DEFAULT_LEFT_HAND_PORT, help="DexH13 serial device for local bridge or observation")
    parser.add_argument("--right-hand-socket", default=os.environ.get("DEXH13_RIGHT_SOCKET"))
    parser.add_argument("--left-hand-socket", default=os.environ.get("DEXH13_LEFT_SOCKET"))
    parser.add_argument("--hand-grasp-config", default=str(DEXMAN_LEROBOT_ROOT / "configs/controller_hand_grasp.yaml"))
    parser.add_argument("--hand-timeout", type=float, default=0.5)
    parser.add_argument("--hand-baud", type=int, default=115200)
    parser.add_argument("--force-torque-port", "--right-force-torque-port", default="COM4")
    parser.add_argument("--left-force-torque-port", default="COM6")
    parser.add_argument("--force-torque-baud", type=int, default=230400)
    parser.add_argument("--force-torque-timeout", type=float, default=0.5)
    parser.add_argument("--feedback-timeout", type=float, default=DEFAULT_FEEDBACK_TIMEOUT)
    parser.add_argument("--camera-port", type=int, default=5000)
    parser.add_argument("--camera-timeout", type=float, default=DEFAULT_CAMERA_TIMEOUT)
    parser.add_argument("--no-camera", action="store_true", help="do not start the ZED; image values are None")
    parser.add_argument("--no-force-torque", action="store_true", help="use zero force values")
    parser.add_argument("--allow-limit-query-failure", action="store_true")
    parser.add_argument("--max-joint-step-rad", type=float, default=DEFAULT_MAX_JOINT_STEP_RAD)
    parser.add_argument("--servo-ah-t", type=float, default=DEFAULT_SERVO_AH_T)
    parser.add_argument("--servo-gain", type=float, default=DEFAULT_SERVO_GAIN)
    parser.add_argument("--dry-run", action="store_true", help="validate policy loading and action parsing without hardware")
    parser.add_argument("--check-dependencies", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.home_timeout) or args.home_timeout <= 0:
        parser.error("--home-timeout must be finite and positive")
    external = bool(args.left_hand_socket or args.right_hand_socket)
    if external and not (args.left_hand_socket and args.right_hand_socket):
        parser.error("provide both hand sockets or neither")
    if args.enable_hands and (external or args.no_control or args.check_hands or args.dry_run or args.check_dependencies):
        parser.error("--enable-hands is only for live with locally managed bridges")
    if args.check_hands and (external or args.no_control or args.dry_run):
        parser.error("hands-check requires local hand ports without socket overrides")
    if not (args.check_dependencies or args.dry_run or args.no_control or args.check_hands):
        if args.rate_hz <= 5:
            parser.error("live requires --rate-hz > 5 for the 200 ms hand command timeout")
        if not external and not args.enable_hands:
            parser.error("run hands-check first; only if initialized this power cycle, pass --enable-hands for local bridges")
        if not args.workspace_clear:
            parser.error("live starts with Home; confirm empty hands and clear workspace with --workspace-clear")
        if args.allow_limit_query_failure or args.max_joint_step_rad <= 0 or args.no_camera:
            parser.error("live Home requires verified joint limits, a positive step limit and camera")
    if args.print_every <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        parser.error("--print-every and --max-steps must be positive")
    if not 100 <= args.servo_gain <= 2000 or not 0 < args.rate_hz <= 100:
        parser.error("expected --servo-gain 100..2000 and --rate-hz in (0, 100]")
    if not math.isfinite(args.max_joint_step_rad):
        parser.error("--max-joint-step-rad must be finite")
    if args.hand_timeout <= 0 or args.force_torque_baud <= 0:
        parser.error("rates and baud values must be greater than zero")
    if args.feedback_timeout <= 0 or args.force_torque_timeout <= 0 or args.camera_timeout <= 0:
        parser.error("timeouts must be greater than zero")
    if args.max_joint_step_rad < 0 or not 0.03 <= args.servo_ah_t <= 0.2:
        parser.error("--max-joint-step-rad must be non-negative and --servo-ah-t must be 0.03..0.2")
    return args


def _diana_sdk_dir():
    return Path(os.environ.get("DIANA_API_DIR", SCRIPT_DIR / "bin")).expanduser().resolve()


def _import_diana_api():
    sdk = _diana_sdk_dir()
    if not (sdk / "DianaApi.py").is_file():
        raise FileNotFoundError(sdk / "DianaApi.py")
    loaded = sys.modules.get("DianaApi")
    if loaded is not None and Path(loaded.__file__).resolve().parent != sdk:
        raise ImportError("A different Diana SDK is already loaded")
    sys.path.insert(0, str(sdk))
    if sys.platform.startswith("linux"):
        import ctypes
        for name in ("libBasicSdk.so", "libToolSdk.so"):
            if (sdk / name).is_file():
                ctypes.CDLL(str(sdk / name), mode=ctypes.RTLD_GLOBAL)
    return importlib.import_module("DianaApi")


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
    for path in (_diana_sdk_dir() / "DianaApi.py", _diana_sdk_dir() / native_name):
        if path.exists():
            print(f"[OK] {path}")
        else:
            failures += 1
            print(f"[MISSING] {path}")
    try:
        sl = importlib.import_module("pyzed.sl")
        print(f"[OK] pyzed.sl: SDK {sl.Camera.get_sdk_version()} ({sl.__file__})")
    except Exception as exc:
        failures += 1
        print(f"[MISSING] pyzed.sl: {exc}")
    return failures


def _warm_up_act(policy, sample):
    # Force independent network queries even when chunk caching is enabled.
    durations = []
    try:
        for _ in range(3):
            policy.reset()
            started = time.monotonic()
            parse_action(call_policy(policy, sample))
            durations.append(round((time.monotonic() - started) * 1000, 1))
    finally:
        policy.reset()
    print(f"[ACT] Warm-up before hardware connection (ms): {durations}", flush=True)


def _dispatch_live(arms, hands, action, stop_event, step, started, last_send, prediction_ms):
    # A status read does not renew the bridge's owner watchdog.
    try:
        for side in SIDES:
            hands._active_from_status(side)
        dispatch = time.monotonic()
        if stop_event.is_set():
            return last_send
        if dispatch - min(started, last_send) >= 0.200:
            raise RuntimeError("Control gap reached 200 ms; refusing stale action")
        for side in SIDES:
            arms[side].command(action[side][0])
        hands.apply_action(action)
        return dispatch
    except Exception as exc:
        now = time.monotonic()
        raise RuntimeError(
            f"Step {step}: prediction={prediction_ms:.1f} ms, "
            f"cycle={(now-started)*1000:.1f} ms, gap={(now-last_send)*1000:.1f} ms: {exc}"
        ) from exc


def run(args):
    policy = load_policy(args.policy, args.model_type)
    use_force = getattr(policy, "use_force_model", None)
    if args.dry_run or use_force is not None:
        sample = {"qpos": np.zeros(ACTION_DIM, dtype=np.float32), "qvel": np.zeros(ACTION_DIM, dtype=np.float32),
                  "contact_force": np.zeros(12, dtype=np.float32), "force": np.zeros(12, dtype=np.float32), "tactile": np.zeros((2, 5, 16), dtype=np.float32),
                  "images": {"color": np.zeros((480, 640, 3), dtype=np.uint8), "overview_left": None, "overview_right": None, "frame_number": -1}, "timestamp": 0.0,
                  "sides": {}, "hand_angles_deg": {}, "hand_tactile_aggregate": {}, "hand_taxels": {}}
        if use_force is not None:
            _warm_up_act(policy, sample)
        if args.dry_run:
            print(f"[Dry-run] Parsed policy action: {parse_action(call_policy(policy, sample))}")
            return 0

    if use_force and args.no_force_torque:
        raise ValueError("ft requires both force sensors")
    if use_force is not None and args.no_camera:
        raise ValueError("Both ACT models require camera input")
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    import bare_hand_combined_teleop as teleop
    stop_event = threading.Event()
    arms = {}
    hands = PolicyHands(args)
    force_source = None
    camera_sink = None
    camera = None
    api = None
    previous_hand = {side: None for side in SIDES}
    return_code = 0
    resources = ExitStack()
    try:
        targets, home_vel, home_acc = act_home.home_config(DEXMAN_LEROBOT_ROOT)
        if not args.no_control:
            propose = resources.enter_context(act_home.home_solver(DEXMAN_LEROBOT_ROOT, targets))
        if use_force is not False and not args.no_force_torque:
            force_source = ForceSource(args, stop_event)
            force_source.start()
        if not args.no_camera:
            camera_sink = LatestFrameSink(args.camera_timeout)
            # The training scene video stores the full 1280x720 left eye.
            class SceneCamera(teleop.Zed720CameraStreamer):
                @staticmethod
                def configure_init_parameters(sl, init_params):
                    init_params.camera_resolution = sl.RESOLUTION.HD720
                    init_params.camera_fps = 30
                    init_params.depth_mode = sl.DEPTH_MODE.NONE

                def _prepare_recording_frame(self, frame):
                    return frame.copy()

            camera = SceneCamera(
                args.camera_port,
                stop_event,
                jpeg_quality=90,
                frame_sink=camera_sink,
                record_image_scale=1.0,
            )
            camera.start()
            if camera_sink.wait_for_frame(args.camera_timeout) is None:
                raise RuntimeError("camera did not provide a frame before timeout")
        hands.start()
        api = _import_diana_api()
        arms = {
            side: PolicyArm(side, getattr(args, f"{side}_arm_ip"), api, args.max_joint_step_rad,
                            1.0 / args.rate_hz, args.servo_ah_t, args.servo_gain,
                            args.allow_limit_query_failure, no_control=args.no_control)
            for side in SIDES
        }
        for arm in arms.values():
            arm.connect()
        for side, arm in arms.items():
            error = np.max(np.abs(arm.joints - targets[side]))
            print(f"[Home] {side} max joint error {error:.4f} rad")
        if not args.no_control:
            for side, arm in arms.items():
                if np.any(targets[side] < arm.lower) or np.any(targets[side] > arm.upper):
                    raise RuntimeError(f"{side} Home outside joint limits")
                if not api.changeControlMode(api.mode_e.T_MODE_POSITION, ipAddress=arm.ip):
                    raise RuntimeError(f"{side} cannot enter position mode for Home")
            if stop_event.is_set():
                raise RuntimeError("Startup cancelled before hand enable")
            hands.enable_owned()
            act_home.return_home(arms, hands, targets, propose, args, stop_event, home_vel, home_acc)
            # Exclude queued frames and the grab already in flight at arrival.
            with camera._frame_lock:
                after = camera.frames_queued + 1
            deadline = time.monotonic() + args.camera_timeout
            while camera_sink.wait_for_frame(0.05, after=after) is None:
                if stop_event.is_set() or time.monotonic() >= deadline:
                    raise TimeoutError("No fresh ZED frame after Home")
                for client in hands.clients.values():
                    client.heartbeat()
            if callable(getattr(policy, "reset", None)):
                policy.reset()
        print(f"[Run] {'Observe only' if args.no_control else 'Live control'} at {args.rate_hz:.1f} Hz. Press Ctrl+C to stop.")
        period = 1.0 / args.rate_hz
        last_send = time.monotonic()
        if not args.no_control:
            for client in hands.clients.values():
                client.heartbeat()
        next_tick = time.monotonic()
        start_time = next_tick
        step = 0
        while not stop_event.is_set():
            now = time.monotonic()
            dt = period if step == 0 else max(now - (next_tick - period), 1e-6)
            observation = build_observation(arms, hands, force_source, camera_sink, now - start_time,
                                             previous_hand, dt)
            if step == 0 and not args.no_control:
                act_home.verify_start(arms, targets)
                act_home.check_open(observation["sides"])
            predict_start = time.monotonic()
            action = parse_action(call_policy(policy, observation))
            prediction_ms = (time.monotonic() - predict_start) * 1000
            if step == 0:
                print(f"[ACT] First observation prediction: {prediction_ms:.1f} ms")
            if stop_event.is_set():
                break
            if args.print_joints and step % args.print_every == 0:
                print(f"[Step {step}] qpos={observation['qpos'].round(5)} targets={action}")
            if not args.no_control:
                last_send = _dispatch_live(arms, hands, action, stop_event, step, now,
                                           last_send, prediction_ms)
            step += 1
            if args.max_steps is not None and step >= args.max_steps:
                break
            next_tick += period
            remaining = next_tick - time.monotonic()
            if remaining > 0:
                stop_event.wait(remaining)
            elif -remaining > period:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print("\n[Run] Ctrl+C received; shutting down.")
    except Exception as exc:
        import traceback
        traceback.print_exc()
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
        resources.close()
        if camera is not None:
            camera.stop()
    return return_code


def main(argv=None):
    args = parse_args(argv)
    if args.check_dependencies:
        return 1 if check_dependencies() else 0
    if args.check_hands:
        hands = PolicyHands(args)
        try:
            hands.start()
            feedback = hands.feedback()
            for side, data in feedback.items():
                thumb = hands.active_names.index("thumb_joint2")
                print(f"[Hands] {side} closure={data['hand_open']:.3f}, "
                      f"thumb_joint2={data['active_rad'][thumb]:.4f} rad, "
                      f"target={data['home_active_rad'][thumb]:.4f} rad, motors disabled", flush=True)
            if not act_home.hands_ready(feedback):
                print("[Hands] Outside start pose; live will open hands before arm Home.")
            return 0
        except Exception as exc:
            print(f"[Hands] {exc}", file=sys.stderr)
            return 1
        finally:
            hands.stop()
    overrides = {key.upper(): str(value) for key, value in vars(args).items()
                 if key.startswith("act_") and value is not None}
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        return run(args)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    raise SystemExit(main())
