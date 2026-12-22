"""Combined ZED streaming, Dexmo hand control, and Diana arm teleoperation.

Hardware is initialized in this order: camera, selected hand(s), selected arm(s).
The source scripts remain independent and are not modified by this runner.
"""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import importlib
import math
import os
from pathlib import Path
import queue
import socket
import struct
import sys
import threading
import time


SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_CAMERA_PORT = 5000
DEFAULT_TACTILE_PORT = 60000
DEFAULT_DATA_HOST = "127.0.0.1"
DEFAULT_DATA_PORT = 55555
DEFAULT_LEFT_HAND_PORT = "COM9"
DEFAULT_RIGHT_HAND_PORT = "COM8"
DEFAULT_BAUD_RATE = 115200
DEFAULT_RECORD_HZ = 20.0


def close_socket(sock):
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


class CameraStreamer:
    """Own the ZED camera and stream side-by-side JPEG frames over TCP."""

    def __init__(
        self,
        port,
        stop_event,
        jpeg_quality=90,
        video_path=None,
        video_fps=None,
        video_start_event=None,
    ):
        self.port = port
        self.stop_event = stop_event
        self.jpeg_quality = jpeg_quality
        self.video_path = Path(video_path) if video_path is not None else None
        self.video_fps = video_fps
        self.video_start_event = video_start_event
        self.cv2 = None
        self.sl = None
        self.zed = None
        self.server_socket = None
        self.client_socket = None
        self.thread = None
        self.video_writer = None
        self.video_frames_written = 0

    def start(self):
        try:
            self.cv2 = importlib.import_module("cv2")
            self.sl = importlib.import_module("pyzed.sl")
        except ImportError as exc:
            raise RuntimeError(
                "camera dependencies are unavailable; run --check-dependencies"
            ) from exc

        self.zed = self.sl.Camera()
        init_params = self.sl.InitParameters()
        init_params.camera_resolution = self.sl.RESOLUTION.HD720
        init_params.camera_fps = 60
        init_params.depth_mode = self.sl.DEPTH_MODE.NONE

        error = self.zed.open(init_params)
        if error != self.sl.ERROR_CODE.SUCCESS:
            self.zed.close()
            self.zed = None
            raise RuntimeError(f"ZED camera open failed: {error}")

        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.setblocking(False)
            self.server_socket.bind(("0.0.0.0", self.port))
            self.server_socket.listen(1)
        except Exception:
            self.stop()
            raise

        self.thread = threading.Thread(
            target=self._run, name="zed-streamer", daemon=True
        )
        self.thread.start()
        print(f"[Check 1/3] Camera ready; HD stream listening on TCP {self.port}.")

    def _open_video_writer(self, frame):
        if self.video_path is None or self.video_writer is not None:
            return
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        height, width = frame.shape[:2]
        fps = float(self.video_fps or 30.0)
        fourcc = self.cv2.VideoWriter_fourcc(*"mp4v")
        writer = self.cv2.VideoWriter(
            str(self.video_path), fourcc, fps, (width, height)
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"could not open ZED video file {self.video_path}")
        self.video_writer = writer
        print(
            f"[Record] Writing ZED side-by-side video at {fps:.0f} FPS to "
            f"{self.video_path}"
        )

    def _write_video_frame(self, frame):
        if self.video_path is None or (
            self.video_start_event is not None
            and not self.video_start_event.is_set()
        ):
            return
        self._open_video_writer(frame)
        self.video_writer.write(frame)
        self.video_frames_written += 1

    def _accept_viewer(self):
        if self.client_socket is not None:
            return
        try:
            connection, address = self.server_socket.accept()
        except (BlockingIOError, socket.timeout):
            return
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.settimeout(0.25)
        self.client_socket = connection
        print(f"[Camera] Viewer connected from {address}.")

    def _send_frame(self, frame):
        if self.client_socket is None:
            return
        try:
            ok, encoded = self.cv2.imencode(
                ".jpg",
                frame,
                [int(self.cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok:
                return
            payload = encoded.tobytes()
            self.client_socket.sendall(struct.pack("<L", len(payload)) + payload)
        except (ConnectionError, OSError) as exc:
            if not self.stop_event.is_set():
                print(f"[Camera] Viewer disconnected: {exc}")
            close_socket(self.client_socket)
            self.client_socket = None

    def _run(self):
        runtime = self.sl.RuntimeParameters()
        image_sl = self.sl.Mat()

        try:
            while not self.stop_event.is_set():
                self._accept_viewer()
                if (self.video_path is None and self.client_socket is None
                        and getattr(self, "frame_sink", None) is None):
                    self.stop_event.wait(0.01)
                    continue
                if self.zed.grab(runtime) != self.sl.ERROR_CODE.SUCCESS:
                    self.stop_event.wait(0.001)
                    continue

                self.zed.retrieve_image(image_sl, self.sl.VIEW.SIDE_BY_SIDE)
                image = image_sl.get_data()
                frame = self.cv2.cvtColor(image, self.cv2.COLOR_BGRA2BGR)
                self._write_video_frame(frame)
                self._send_frame(frame)
        except OSError:
            if not self.stop_event.is_set():
                raise
        except Exception as exc:
            print(f"[Camera] Capture/recording failure: {exc}", file=sys.stderr)
            self.stop_event.set()
        finally:
            close_socket(self.client_socket)
            self.client_socket = None
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
                print(
                    f"[Record] Closed {self.video_path} "
                    f"({self.video_frames_written} frames)"
                )

    def stop(self):
        close_socket(self.client_socket)
        close_socket(self.server_socket)
        self.client_socket = None
        self.server_socket = None
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.zed is not None:
            self.zed.close()
            self.zed = None
        print("[Camera] Closed.")


class HandSubsystem:
    """Run selected serial hands, Leap frame input, and tactile UDP output."""

    def __init__(self, args, sides, stop_event, record_hand_angles=False):
        self.args = args
        self.sides = sides
        self.stop_event = stop_event
        self.record_hand_angles = record_hand_angles
        self.module = None
        self.hands = {}
        self.latest_measured_angles = {side: [""] * 6 for side in sides}
        self.measured_angle_valid = {side: False for side in sides}
        self.state_lock = threading.Lock()
        self.data_socket = None
        self.tactile_socket = None
        self.frame_reader = None
        self.threads = []

    def start(self):
        try:
            self.module = importlib.import_module("connect2")
        except ImportError as exc:
            raise RuntimeError(
                "hand dependencies are unavailable; run --check-dependencies"
            ) from exc

        self.module.reset_tactile_data()
        ports = {
            "left": self.args.left_hand_port,
            "right": self.args.right_hand_port,
        }

        try:
            for side in self.sides:
                controller = self.module.SerialHandController(
                    ports[side],
                    is_right=(side == "right"),
                    baudrate=self.args.hand_baud,
                )
                if self.record_hand_angles and not callable(
                    getattr(controller, "read_angles", None)
                ):
                    raise RuntimeError(
                        "recording requires SerialHandController.read_angles()"
                    )
                if not controller.connect():
                    raise RuntimeError(
                        f"{side} hand connection failed on {ports[side]}"
                    )
                self.hands[side] = controller

            self.data_socket = socket.create_connection(
                (self.args.data_host, self.args.data_port), timeout=3.0
            )
            self.data_socket.settimeout(None)
            self.frame_reader = self.module.src.frame_read_worker(
                self.data_socket, stop_event=self.stop_event, verbose=False
            )

            self.tactile_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.tactile_socket.settimeout(0.5)
            self.tactile_socket.bind(("0.0.0.0", self.args.tactile_port))

            self.threads = [
                threading.Thread(
                    target=self.frame_reader.worker, name="hand-frame-reader"
                ),
                threading.Thread(target=self._control_loop, name="hand-control"),
                threading.Thread(target=self._tactile_loop, name="tactile-server"),
            ]
            for thread in self.threads:
                thread.start()
        except Exception:
            self._close_unstarted_resources()
            raise

        side_names = ", ".join(side.upper() for side in self.sides)
        print(
            f"[Check 2/3] Hand ready ({side_names}); data source "
            f"{self.args.data_host}:{self.args.data_port}, tactile UDP "
            f"{self.args.tactile_port}."
        )

    def _close_unstarted_resources(self):
        close_socket(self.data_socket)
        close_socket(self.tactile_socket)
        for hand in self.hands.values():
            hand.send_zero_position()
            hand.close()
        self.hands.clear()

    def _control_loop(self):
        period = 1.0 / 60.0
        try:
            while not self.stop_event.is_set():
                loop_start = time.monotonic()
                latest_frame = None
                try:
                    while True:
                        latest_frame = self.frame_reader.frame_queue.get_nowait()
                except queue.Empty:
                    pass

                if latest_frame is not None:
                    self._apply_frame(latest_frame)

                self._poll_hand_feedback()

                remaining = period - (time.monotonic() - loop_start)
                if remaining > 0:
                    self.stop_event.wait(remaining)
        finally:
            for hand in self.hands.values():
                hand.send_zero_position()
            for hand in self.hands.values():
                hand.close()
            print("[Hand] Serial ports closed.")

    def _poll_hand_feedback(self):
        for side, hand in self.hands.items():
            if self.record_hand_angles:
                measured_angles = hand.read_angles()
                if measured_angles is not None:
                    with self.state_lock:
                        self.latest_measured_angles[side] = list(measured_angles)
                        self.measured_angle_valid[side] = True
            hand.read_tactile()

    def _apply_frame(self, frame):
        if not hasattr(frame, "frameMessages"):
            return
        for frame_message in frame.frameMessages:
            if not hasattr(frame_message, "handMessage"):
                continue
            hand_message = frame_message.handMessage
            is_right = bool(
                getattr(getattr(frame_message, "deviceMessage", None), "isRight", True)
            )
            side = "right" if is_right else "left"
            controller = self.hands.get(side)
            if controller is None:
                continue

            fields = (
                "thumb_rotate",
                "thumb_bend",
                "index_bend",
                "middle_bend",
                "ring_bend",
                "pinky_bend",
            )
            angles = [
                int(self.module._map_to_deg(getattr(hand_message, field, 0.0)))
                for field in fields
            ]
            controller.send_angles(angles)

    def _tactile_loop(self):
        print(f"[Tactile] Serving 10 floats on UDP {self.args.tactile_port}.")
        while not self.stop_event.is_set():
            try:
                data, address = self.tactile_socket.recvfrom(64)
            except socket.timeout:
                continue
            except OSError:
                break
            if data:
                payload = struct.pack("10f", *self.module.get_shared_data())
                try:
                    self.tactile_socket.sendto(payload, address)
                except OSError:
                    if not self.stop_event.is_set():
                        raise

    def snapshot(self, side):
        with self.state_lock:
            angles = list(self.latest_measured_angles[side])
        tactile = self.module.get_shared_data()
        offset = 5 if side == "right" else 0
        return angles, tactile[offset : offset + 5]

    def raw_tactile_snapshot(self, side):
        return self.module.get_shared_taxels(is_right=(side == "right"))

    def has_valid_tactile(self, side):
        return self.module.has_tactile_data(is_right=(side == "right"))

    def has_valid_angles(self, side):
        with self.state_lock:
            return self.measured_angle_valid[side]

    def stop(self):
        if self.frame_reader is not None:
            self.frame_reader.stop()
        close_socket(self.data_socket)
        close_socket(self.tactile_socket)
        for thread in self.threads:
            thread.join(timeout=2.0)
        self.threads.clear()
        print("[Hand] Data sockets closed.")


class CsvRecorder:
    """Record synchronized hand state and measured arm state."""

    HAND_COLUMNS = [
        "hand_measured_thumb_rotate_deg",
        "hand_measured_thumb_bend_deg",
        "hand_measured_index_bend_deg",
        "hand_measured_middle_bend_deg",
        "hand_measured_ring_bend_deg",
        "hand_measured_pinky_bend_deg",
    ]
    HAND_COMMAND_COLUMNS = [
        "hand_command_thumb_rotate_deg",
        "hand_command_thumb_bend_deg",
        "hand_command_index_bend_deg",
        "hand_command_middle_bend_deg",
        "hand_command_ring_bend_deg",
        "hand_command_pinky_bend_deg",
    ]
    HAND_STATE_COLUMNS = ["hand_open"]
    TACTILE_COLUMNS = [
        "tactile_thumb",
        "tactile_index",
        "tactile_middle",
        "tactile_ring",
        "tactile_pinky",
    ]
    TAXEL_COLUMNS = [
        f"tactile_{finger}_taxel_{index:02d}_raw"
        for finger in ("thumb", "index", "middle", "ring", "pinky")
        for index in range(1, 17)
    ]
    JOINT_COLUMNS = [f"arm_joint_{index}_rad" for index in range(1, 8)]
    JOINT_ANGULAR_VEL_COLUMNS = [
        f"arm_joint_{index}_angular_vel_rad_s" for index in range(1, 8)
    ]
    TCP_COLUMNS = [
        "arm_tcp_x_m",
        "arm_tcp_y_m",
        "arm_tcp_z_m",
        "arm_tcp_rx_rad",
        "arm_tcp_ry_rad",
        "arm_tcp_rz_rad",
    ]
    COMMAND_COLUMNS = [
        "arm_cmd_x_m",
        "arm_cmd_y_m",
        "arm_cmd_z_m",
        "arm_cmd_rx_rad",
        "arm_cmd_ry_rad",
        "arm_cmd_rz_rad",
    ]

    def __init__(
        self,
        path,
        rate_hz,
        hand_subsystem,
        arms,
        diana_api,
        include_raw_taxels=False,
        include_command_pose=True,
        auxiliary_sensor=None,
        recording_started_event=None,
        include_hand_commands=False,
        act_mode=False,
        hand_command_mode="angles",
        include_joint_angular_velocity=False,
        arm_io_locks=None,
    ):
        self.path = path
        self.period = 1.0 / rate_hz
        self.hand_subsystem = hand_subsystem
        self.arms = arms
        self.diana_api = diana_api
        self.include_raw_taxels = include_raw_taxels
        self.include_command_pose = include_command_pose
        self.auxiliary_sensor = auxiliary_sensor
        self.recording_started_event = recording_started_event
        self.include_hand_commands = include_hand_commands
        self.act_mode = act_mode
        self.include_joint_angular_velocity = include_joint_angular_velocity
        self.arm_io_locks = arm_io_locks or {}
        if hand_command_mode not in ("angles", "binary"):
            raise ValueError("hand_command_mode must be 'angles' or 'binary'")
        self.hand_command_mode = hand_command_mode
        self.start_monotonic = None
        self.next_sample = time.monotonic()
        self.last_flush = None
        self.file = None
        self.writer = None
        self.last_sample_time = None
        self._last_auxiliary_values = []
        # Auxiliary force/torque values are recorded relative to the first
        # fresh sample in each recording session.  This removes the static
        # sensor/tool load without changing the reader's raw snapshot API.
        self.auxiliary_baseline = None
        print("[Record] Armed; waiting for valid hand and arm data.")

    @staticmethod
    def _all_finite(values):
        try:
            return all(math.isfinite(float(value)) for value in values)
        except (TypeError, ValueError):
            return False

    def _collect_rows(self, now):
        rows = []
        auxiliary_values = []
        if self.auxiliary_sensor is not None:
            auxiliary_values = self.auxiliary_sensor.snapshot(now)
            if auxiliary_values is None:
                return None
            if self.auxiliary_baseline is None:
                self.auxiliary_baseline = list(auxiliary_values)
                labels = getattr(self.auxiliary_sensor, "COLUMNS", ())
                if labels and len(labels) == len(self.auxiliary_baseline):
                    baseline_text = ", ".join(
                        f"{label}={value:.3f}"
                        for label, value in zip(labels, self.auxiliary_baseline)
                    )
                else:
                    baseline_text = ", ".join(
                        f"{value:.3f}" for value in self.auxiliary_baseline
                    )
                print(f"[Record] Auxiliary baseline captured: {baseline_text}")
            auxiliary_values = [
                value - baseline
                for value, baseline in zip(
                    auxiliary_values, self.auxiliary_baseline
                )
            ]
        self._last_auxiliary_values = list(auxiliary_values)

        for side, arm in self.arms.items():
            arm_input_valid = (
                arm.initialized_offset
                and not arm.fault_latched
                and (now - arm.last_packet_ts) <= 0.25
            )
            if not arm_input_valid or not self.hand_subsystem.has_valid_angles(side):
                return None

            if (
                self.include_raw_taxels
                and not self.hand_subsystem.has_valid_tactile(side)
            ):
                return None

            angles, tactile = self.hand_subsystem.snapshot(side)
            hand_commands = []
            if self.include_hand_commands:
                snapshot_name = (
                    "hand_state_snapshot"
                    if self.hand_command_mode == "binary"
                    else "command_snapshot"
                )
                command_snapshot = getattr(self.hand_subsystem, snapshot_name, None)
                if not callable(command_snapshot):
                    return None
                hand_commands = list(command_snapshot(side))
            taxels = (
                self.hand_subsystem.raw_tactile_snapshot(side)
                if self.include_raw_taxels
                else []
            )
            joints = [0.0] * arm.joint_count
            joint_angular_velocities = [0.0] * arm.joint_count
            tcp_pose = [0.0] * 6
            arm_io_lock = self.arm_io_locks.get(side)
            if arm_io_lock is not None:
                arm_io_lock.acquire()
            try:
                if not self.diana_api.getJointPos(joints, ipAddress=arm.ip):
                    return None
                if self.include_joint_angular_velocity and not self.diana_api.getJointAngularVel(
                    joint_angular_velocities, ipAddress=arm.ip
                ):
                    return None
                if not self.diana_api.getTcpPos(tcp_pose, ipAddress=arm.ip):
                    return None
                command_pose = list(arm.cmd_pose) if self.include_command_pose else []
            finally:
                if arm_io_lock is not None:
                    arm_io_lock.release()

            joints = list(joints[:7])
            joint_angular_velocities = list(joint_angular_velocities[:7])
            hand_values = [] if self.hand_command_mode == "binary" else angles
            values = (
                hand_values
                + tactile
                + taxels
                + hand_commands
                + ([] if self.act_mode else auxiliary_values)
                + joints
                + (
                    joint_angular_velocities
                    if self.include_joint_angular_velocity
                    else []
                )
                + tcp_pose
                + command_pose
            )
            # Binary hand-state commands are intentionally text ("yes"/"no").
            # Validate all sensor/pose values while excluding those labels.
            values_for_validation = values
            if self.include_hand_commands and self.hand_command_mode == "binary":
                values_for_validation = (
                    hand_values
                    + tactile
                    + taxels
                    + ([] if self.act_mode else auxiliary_values)
                    + joints
                    + (
                        joint_angular_velocities
                        if self.include_joint_angular_velocity
                        else []
                    )
                    + tcp_pose
                    + command_pose
                )
            validation_values = values_for_validation + (
                auxiliary_values if self.act_mode else []
            )
            if (
                len(joints) != 7
                or (
                    self.include_joint_angular_velocity
                    and len(joint_angular_velocities) != 7
                )
                or not self._all_finite(validation_values)
            ):
                return None
            rows.append((side, values))
        return rows

    def _side_columns(self):
        hand_columns = (
            self.HAND_STATE_COLUMNS
            if self.hand_command_mode == "binary"
            else self.HAND_COLUMNS
        )
        columns = list(hand_columns) + list(self.TACTILE_COLUMNS)
        if self.include_raw_taxels:
            columns += self.TAXEL_COLUMNS
        if self.include_hand_commands and self.hand_command_mode != "binary":
            columns += self.HAND_COMMAND_COLUMNS
        columns += self.JOINT_COLUMNS
        if self.include_joint_angular_velocity:
            columns += self.JOINT_ANGULAR_VEL_COLUMNS
        columns += self.TCP_COLUMNS
        if self.include_command_pose:
            columns += self.COMMAND_COLUMNS
        return columns

    def _start(self, now):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        columns = (
            ["elapsed_s", "utc_time", "side"]
            + (
                self.HAND_STATE_COLUMNS
                if self.hand_command_mode == "binary"
                else self.HAND_COLUMNS
            )
            + self.TACTILE_COLUMNS
        )
        if self.include_raw_taxels:
            columns += self.TAXEL_COLUMNS
        if self.include_hand_commands and self.hand_command_mode != "binary":
            columns += self.HAND_COMMAND_COLUMNS
        if self.auxiliary_sensor is not None:
            columns += list(self.auxiliary_sensor.COLUMNS)
        columns += self.JOINT_COLUMNS
        if self.include_joint_angular_velocity:
            columns += self.JOINT_ANGULAR_VEL_COLUMNS
        columns += self.TCP_COLUMNS
        if self.include_command_pose:
            columns += self.COMMAND_COLUMNS
        if self.act_mode:
            side_columns = self._side_columns()
            columns = ["elapsed_s", "utc_time"] + [
                f"{side}_{column}"
                for side in self.arms
                for column in side_columns
            ]
            if self.auxiliary_sensor is not None:
                columns += list(self.auxiliary_sensor.COLUMNS)
        self.writer.writerow(columns)
        self.start_monotonic = now
        self.last_flush = now
        print(f"[Record] Valid data received; writing to {self.path}")

    def sample_if_due(self, now):
        """Write one synchronized sample when due and return whether it was written."""
        if now < self.next_sample:
            return False
        while self.next_sample <= now:
            self.next_sample += self.period

        rows = self._collect_rows(now)
        if rows is None:
            return False
        if self.file is None:
            self._start(now)

        utc_stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        elapsed = now - self.start_monotonic
        if self.act_mode:
            values = [value for _side, row_values in rows for value in row_values]
            self.writer.writerow(
                [f"{elapsed:.6f}", utc_stamp]
                + values
                + self._last_auxiliary_values
            )
        else:
            for side, values in rows:
                self.writer.writerow([f"{elapsed:.6f}", utc_stamp, side] + values)
        if self.recording_started_event is not None:
            self.recording_started_event.set()
        self.last_sample_time = now

        if now - self.last_flush >= 1.0:
            self.file.flush()
            self.last_flush = now
        return True

    def close(self):
        if self.file is not None:
            self.file.flush()
            self.file.close()
            self.file = None
            print(f"[Record] Closed {self.path}")
        else:
            print("[Record] No file created because valid data was not received.")


def import_arm_module():
    """Import teleop3 and preserve its lazily loaded native algorithm module."""
    original_cwd = Path.cwd()
    try:
        module = importlib.import_module("teleop3")
        if os.name == "nt":
            generic_algorithm = SCRIPT_DIR / "bin" / "GenericAlgorithm.dll"
            try:
                handle = ctypes.WinDLL(str(generic_algorithm), winmode=0)
                getattr(handle, "genericmethod_create")
            except (OSError, AttributeError) as exc:
                raise RuntimeError(
                    f"failed to load Diana generic algorithm library: {exc}"
                ) from exc
            module._combined_generic_algorithm_handle = handle
        return module
    except ImportError as exc:
        raise RuntimeError(
            "arm dependencies are unavailable; run --check-dependencies"
        ) from exc
    finally:
        os.chdir(original_cwd)


def install_error_poll_compat(module):
    """Adapt the Diana SDK result tuple and stop polling unsupported firmware."""
    raw_require_error = getattr(module.DianaApi, "requireHandlingError", None)
    if not callable(raw_require_error):
        return

    def require_error_pending(ipAddress=""):
        try:
            result = raw_require_error(ipAddress=ipAddress)
        except Exception as exc:
            module.DianaApi.requireHandlingError = None
            print(
                "[Arm] Optional controller-error poll disabled after SDK failure: "
                f"{exc}. Joint position/velocity safety checks remain active."
            )
            return False, 0

        if not isinstance(result, tuple) or len(result) < 2 or not result[0]:
            module.DianaApi.requireHandlingError = None
            print(
                "[Arm] Optional controller-error poll is unsupported and has been "
                "disabled. Joint position/velocity safety checks remain active."
            )
            return False, 0

        error_code = int(result[1])
        return bool(error_code), error_code

    module.DianaApi.requireHandlingError = require_error_pending


def start_arms(args, sides):
    module = import_arm_module()
    install_error_poll_compat(module)
    module.UNITY_IP = args.unity_ip
    module.LEFT_CONFIG["ip"] = args.left_arm_ip
    module.RIGHT_CONFIG["ip"] = args.right_arm_ip
    module.LEFT_CONFIG["unity_port"] = args.left_pose_port
    module.RIGHT_CONFIG["unity_port"] = args.right_pose_port

    configs = {"left": module.LEFT_CONFIG, "right": module.RIGHT_CONFIG}
    arms = {}
    try:
        for side in sides:
            arms[side] = module.RobotArm(side.upper(), configs[side])
    except Exception:
        for arm in arms.values():
            arm.cleanup()
        raise

    side_names = ", ".join(side.upper() for side in sides)
    print(f"[Check 3/3] Arm ready ({side_names}).")
    return module, arms


def check_dependencies():
    checks = [
        ("numpy", "numpy", None),
        ("OpenCV", "cv2", None),
        ("pyserial", "serial", None),
        ("protobuf", "google.protobuf", None),
        ("ZED Python API", "pyzed.sl", None),
    ]
    failures = 0
    for label, module_name, _ in checks:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "available")
            print(f"[OK] {label}: {version}")
        except Exception as exc:
            failures += 1
            print(f"[MISSING] {label}: {exc}")

    required_paths = [
        SCRIPT_DIR / "connect2.py",
        SCRIPT_DIR / "teleop3.py",
        SCRIPT_DIR / "src" / "frame_read_worker.py",
        SCRIPT_DIR / "proto_util" / "message_frame_pb2.py",
        SCRIPT_DIR / "bin" / "DianaApi.py",
    ]
    if os.name == "nt":
        required_paths.append(SCRIPT_DIR / "bin" / "GenericAlgorithm.dll")
    diana_library = (
        SCRIPT_DIR / "bin" / ("DianaApi.dll" if os.name == "nt" else "libDianaApi.so")
    )
    required_paths.append(diana_library)
    for path in required_paths:
        if path.exists():
            print(f"[OK] Local dependency: {path.relative_to(SCRIPT_DIR)}")
        else:
            failures += 1
            print(f"[MISSING] Local dependency: {path}")

    for label, loader in (
        ("hand protocol modules", lambda: importlib.import_module("connect2")),
        ("Diana native SDK wrapper", import_arm_module),
    ):
        try:
            loader()
            print(f"[OK] Load test: {label}")
        except Exception as exc:
            failures += 1
            print(f"[MISSING] Load test: {label}: {exc}")

    if sys.version_info[:2] != (3, 13):
        print(
            "[WARN] Bundled pyzed wheel targets CPython 3.13; use a pyzed wheel "
            "matching this interpreter."
        )
    return failures


def jpeg_quality(value):
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 100") from exc
    if not 1 <= parsed <= 100:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 100")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run ZED streaming, selected Dexmo hand(s), and selected Diana arm(s)."
    )
    parser.add_argument("-l", "--left", action="store_true", help="use only left hand and arm")
    parser.add_argument("-r", "--right", action="store_true", help="use only right hand and arm")
    parser.add_argument(
        "--record",
        nargs="?",
        const="",
        metavar="CSV_PATH",
        help="record arm and hand data; omit CSV_PATH for an automatic filename",
    )
    parser.add_argument("--record-hz", type=float, default=DEFAULT_RECORD_HZ)
    parser.add_argument("--camera-port", type=int, default=DEFAULT_CAMERA_PORT)
    parser.add_argument(
        "--jpeg-quality", type=jpeg_quality, default=90, metavar="1..100"
    )
    parser.add_argument("--left-hand-port", default=DEFAULT_LEFT_HAND_PORT)
    parser.add_argument("--right-hand-port", default=DEFAULT_RIGHT_HAND_PORT)
    parser.add_argument("--hand-baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--data-host", default=DEFAULT_DATA_HOST)
    parser.add_argument("--data-port", type=int, default=DEFAULT_DATA_PORT)
    parser.add_argument("--tactile-port", type=int, default=DEFAULT_TACTILE_PORT)
    parser.add_argument("--unity-ip", default="127.0.0.1")
    parser.add_argument("--left-arm-ip", default="192.168.11.60")
    parser.add_argument("--right-arm-ip", default="192.168.11.61")
    parser.add_argument("--left-pose-port", type=int, default=5005)
    parser.add_argument("--right-pose-port", type=int, default=5006)
    parser.add_argument(
        "--check-dependencies",
        action="store_true",
        help="report software/local SDK dependencies without opening hardware",
    )
    args = parser.parse_args(argv)
    if args.record_hz <= 0:
        parser.error("--record-hz must be greater than zero")
    return args


def selected_sides(args):
    if args.left and not args.right:
        return ["left"]
    if args.right and not args.left:
        return ["right"]
    return ["left", "right"]


def recording_path(value):
    if value:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SCRIPT_DIR / "recordings" / f"teleop_{timestamp}.csv"


def main(argv=None):
    args = parse_args(argv)
    if args.check_dependencies:
        return 1 if check_dependencies() else 0

    sides = selected_sides(args)
    output_path = recording_path(args.record) if args.record is not None else None
    stop_event = threading.Event()
    camera = CameraStreamer(args.camera_port, stop_event, args.jpeg_quality)
    hands = HandSubsystem(
        args,
        sides,
        stop_event,
        record_hand_angles=(output_path is not None),
    )
    arm_module = None
    arms = {}
    recorder = None

    try:
        camera.start()
        hands.start()
        arm_module, arms = start_arms(args, sides)
        if output_path is not None:
            recorder = CsvRecorder(
                output_path,
                args.record_hz,
                hands,
                arms,
                arm_module.DianaApi,
            )

        target_period = 1.0 / arm_module.CONTROL_HZ
        next_tick = time.monotonic()
        last_handshake = next_tick
        print(
            f"[Run] Combined teleoperation active at {arm_module.CONTROL_HZ:.0f} Hz. "
            "Press Ctrl+C to stop."
        )
        while not stop_event.is_set():
            for arm in arms.values():
                arm.update()

            now = time.monotonic()
            if recorder is not None:
                recorder.sample_if_due(now)
            if now - last_handshake > 2.0:
                for arm in arms.values():
                    arm.send_handshake()
                last_handshake = now

            next_tick += target_period
            sleep_duration = next_tick - time.monotonic()
            if sleep_duration > 0:
                stop_event.wait(sleep_duration)
            elif -sleep_duration > target_period:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print("\n[Main] Ctrl+C received; shutting down.")
    except Exception as exc:
        print(f"[Main] Startup/runtime failure: {exc}", file=sys.stderr)
        return_code = 1
    else:
        return_code = 0
    finally:
        stop_event.set()
        if recorder is not None:
            recorder.close()
        for arm in arms.values():
            arm.cleanup()
        hands.stop()
        camera.stop()
        print("[Main] Shutdown complete.")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
