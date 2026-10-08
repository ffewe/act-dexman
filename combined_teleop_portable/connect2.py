from socket import *
import math
import queue
import struct
import threading
import time

import serial
import src

# ================= CONFIGURATION =================
LEFT_HAND_PORT = "COM9"
RIGHT_HAND_PORT = "COM8"
BAUD_RATE = 115200

# Tactile Sensor Config
SENSOR_DIVISOR = 3000.0

# Native Force Control (protocol V1.5, commands 0x40/0x4A)
# Six-axis order: thumb rotation, thumb bend, index, middle, ring, pinky.
# Five-threshold order: thumb bend, index, middle, ring, pinky.
LEFT_FORCE_CONTROL_ENABLES = (1, 1, 1, 1, 1, 1)
LEFT_FORCE_CONTROL_SPEEDS = (200, 200, 200, 200, 200, 200)  # 20..200
LEFT_FORCE_CONTROL_INITIAL_ANGLES = (75, 15, 15, 15, 15, 15)  # 0..90 degrees
LEFT_FORCE_CONTROL_MAXIMUM_ANGLES = (75, 40, 40, 40, 40, 40)  # 0..90 degrees
LEFT_FORCE_CONTROL_THRESHOLDS = (150, 150, 150, 150, 150)  # 20..1000
LEFT_FORCE_CONTROL_USE_CURRENT_ANGLES_AS_INITIAL = True
LEFT_FORCE_CONTROL_TRIGGER_ANGLE = 30.0  # mean bend, degrees
LEFT_FORCE_CONTROL_RELEASE_ANGLE = 15.0  # mean bend, degrees
LEFT_FORCE_CONTROL_QUEST_START_HOLD_SECONDS = 1.0

RIGHT_FORCE_CONTROL_ENABLES = (1, 1, 1, 1, 1, 1)
RIGHT_FORCE_CONTROL_SPEEDS = (200, 200, 200, 200, 200, 200)  # 20..200
RIGHT_FORCE_CONTROL_INITIAL_ANGLES = (75, 25, 25, 25, 25, 25)  # 0..90 degrees
RIGHT_FORCE_CONTROL_MAXIMUM_ANGLES = (75, 43, 43, 43, 43, 43)  #0..90 degrees
RIGHT_FORCE_CONTROL_THRESHOLDS = (150, 150, 150, 150, 150)  # 20..1000
RIGHT_FORCE_CONTROL_USE_CURRENT_ANGLES_AS_INITIAL = True
RIGHT_FORCE_CONTROL_TRIGGER_ANGLE = 30.0  # mean bend, degrees
RIGHT_FORCE_CONTROL_RELEASE_ANGLE = 15.0  # mean bend, degrees
RIGHT_FORCE_CONTROL_QUEST_START_HOLD_SECONDS = 1.0

# Server Config (Python listens here)
SERVER_IP = "0.0.0.0"
SERVER_PORT = 60000

# Data Source Connection (Leap)
HOST_IP = "127.0.0.1"
HOST_PORT = 55555
# =================================================

# --- Global Shared Data (Thread Safe) ---
# Stores per-finger aggregates and the 16 raw taxels for each of five fingers.
shared_tactile_lock = threading.Lock()
shared_tactile_data = [0.0] * 10
shared_tactile_taxels = [0] * 160
shared_tactile_valid = [False, False]


def reset_tactile_data():
    with shared_tactile_lock:
        shared_tactile_data[:] = [0.0] * 10
        shared_tactile_taxels[:] = [0] * 160
        shared_tactile_valid[:] = [False, False]


def update_hand_data(is_right, new_values, raw_taxels=None):
    """
    Updates specific slices of the global array.
    Left: indices 0-4
    Right: indices 5-9
    """
    global shared_tactile_data
    offset = 5 if is_right else 0

    with shared_tactile_lock:
        for i in range(5):
            shared_tactile_data[offset + i] = new_values[i]
        if raw_taxels is not None:
            taxel_offset = 80 if is_right else 0
            shared_tactile_taxels[taxel_offset : taxel_offset + 80] = raw_taxels
            shared_tactile_valid[1 if is_right else 0] = True


def get_shared_data():
    with shared_tactile_lock:
        return list(shared_tactile_data)


def get_shared_taxels(is_right):
    with shared_tactile_lock:
        offset = 80 if is_right else 0
        return list(shared_tactile_taxels[offset : offset + 80])


def has_tactile_data(is_right):
    with shared_tactile_lock:
        return shared_tactile_valid[1 if is_right else 0]


def get_force_control_config(is_right):
    """Return the native force-control settings for one physical hand."""
    prefix = "RIGHT" if is_right else "LEFT"
    return {
        "enables": globals()[f"{prefix}_FORCE_CONTROL_ENABLES"],
        "speeds": globals()[f"{prefix}_FORCE_CONTROL_SPEEDS"],
        "initial_angles": globals()[f"{prefix}_FORCE_CONTROL_INITIAL_ANGLES"],
        "maximum_angles": globals()[f"{prefix}_FORCE_CONTROL_MAXIMUM_ANGLES"],
        "thresholds": globals()[f"{prefix}_FORCE_CONTROL_THRESHOLDS"],
        "use_current_angles_as_initial": globals()[
            f"{prefix}_FORCE_CONTROL_USE_CURRENT_ANGLES_AS_INITIAL"
        ],
        "trigger_angle": globals()[f"{prefix}_FORCE_CONTROL_TRIGGER_ANGLE"],
        "release_angle": globals()[f"{prefix}_FORCE_CONTROL_RELEASE_ANGLE"],
        "quest_start_hold_seconds": globals()[
            f"{prefix}_FORCE_CONTROL_QUEST_START_HOLD_SECONDS"
        ],
    }


def _clamp(value, lo, hi):
    return max(lo, min(value, hi))


def _map_to_deg(x, in_min=0.0, in_max=1.0, out_min=0.0, out_max=90.0):
    x = _clamp(x, in_min, in_max)
    if in_max == in_min:
        return out_min
    ratio = (x - in_min) / float(in_max - in_min)
    return out_min + ratio * (out_max - out_min)


def _close_socket(sock):
    if not sock:
        return
    try:
        sock.shutdown(SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


class SerialHandController:
    def __init__(self, port_name, is_right, baudrate=115200):
        self.port_name = port_name
        self.is_right = is_right
        self.baudrate = baudrate
        self.ser = None
        self.connected = False
        self._serial_lock = threading.Lock()

        self.H, self.T = 0x5A, 0x5D
        self.CMD, self.LEN = 0x10, 0x11
        self.ANGLE_CMD = 0xF1
        self.ANGLE_QUERY_LEN = 0x07
        self.ANGLE_FRAME_SIZE = 12
        # The manual shows 0x0B, while tested firmware reports the 12-byte frame as 0x0C.
        self.ANGLE_RESPONSE_LENGTHS = (0x0B, self.ANGLE_FRAME_SIZE)

        # Native force-control commands from dexterous-hand protocol V1.5.
        self.FORCE_PARAMETER_CMD = 0x40
        self.FORCE_CONTROL_CMD = 0x4A
        self.FORCE_STATUS_CMD = 0x4B
        self.FORCE_PARAMETER_FRAME_SIZE = 0x28
        self.FORCE_REPLY_SIZE = 0x07
        self.FORCE_STATUS_REPLY_SIZE = 0x0D
        self.force_control_active = False

        # Command to request sensor data
        self.SENSOR_CMD = bytes([0x5A, 0x02, 0x07, 0x00, 0x01, 0x0A, 0x5D])
        self.FRAME_SIZE = 172

    def connect(self):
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
            if self.ser.is_open:
                self.connected = True
                side_name = "RIGHT" if self.is_right else "LEFT"
                print(f"[Serial] {side_name} Hand Connected on {self.port_name}")
                return True
        except Exception as e:
            print(f"[Serial] Error connecting to {self.port_name}: {e}")
        return False

    def _checksum(self, frame):
        if len(frame) < 3:
            return 0
        return sum(frame[1:-2]) & 0xFF

    def _read_exactly(self, size):
        data = bytearray()
        while len(data) < size:
            chunk = self.ser.read(size - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    @staticmethod
    def _validate_values(name, values, count, minimum, maximum):
        values = list(values)
        if len(values) != count:
            raise ValueError(f"{name} must contain {count} values")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value != int(value)
            or not minimum <= int(value) <= maximum
            for value in values
        ):
            raise ValueError(
                f"{name} values must be integers from {minimum} to {maximum}"
            )
        return [int(value) for value in values]

    def _finish_frame(self, frame):
        frame[-2] = self._checksum(frame)
        return bytes(frame)

    def build_force_control_parameters_frame(
        self,
        initial_angles=None,
        maximum_angles=None,
        thresholds=None,
        speed=None,
        enables=None,
    ):
        """Build the serial 0x40 native force-control parameter frame."""
        defaults = get_force_control_config(self.is_right)
        initial_angles = (
            defaults["initial_angles"] if initial_angles is None else initial_angles
        )
        maximum_angles = (
            defaults["maximum_angles"] if maximum_angles is None else maximum_angles
        )
        thresholds = defaults["thresholds"] if thresholds is None else thresholds
        speed = defaults["speeds"] if speed is None else speed
        enables = defaults["enables"] if enables is None else enables
        initial = self._validate_values("initial_angles", initial_angles, 6, 0, 90)
        maximum = self._validate_values("maximum_angles", maximum_angles, 6, 0, 90)
        thresholds = self._validate_values("thresholds", thresholds, 5, 20, 1000)
        enables = self._validate_values("enables", enables, 6, 0, 1)
        speeds = (
            [speed] * 6
            if isinstance(speed, (int, float)) and not isinstance(speed, bool)
            else speed
        )
        speeds = self._validate_values("speed", speeds, 6, 20, 200)

        frame = [self.H, self.FORCE_PARAMETER_CMD, self.FORCE_PARAMETER_FRAME_SIZE, 0]
        # Thumb rotation has no tactile threshold in protocol V1.5.
        frame.extend([enables[0], speeds[0], initial[0], maximum[0]])
        for index in range(1, 6):
            threshold = thresholds[index - 1]
            frame.extend(
                [
                    enables[index],
                    speeds[index],
                    initial[index],
                    maximum[index],
                    (threshold >> 8) & 0xFF,
                    threshold & 0xFF,
                ]
            )
        frame.extend([0, self.T])
        return self._finish_frame(frame)

    def _read_command_reply(self, expected_command, expected_size):
        """Read framed replies, skipping unrelated asynchronously received frames."""
        deadline = time.monotonic() + max(0.1, float(self.ser.timeout or 0.0) * 4)
        while time.monotonic() < deadline:
            if self._read_exactly(1) != bytes([self.H]):
                continue
            header = self._read_exactly(2)
            if len(header) != 2:
                continue
            command, frame_size = header
            if frame_size < 5 or frame_size > 255:
                continue
            remainder = self._read_exactly(frame_size - 3)
            if len(remainder) != frame_size - 3:
                continue
            frame = bytes([self.H, command, frame_size]) + remainder
            if (
                command == expected_command
                and frame_size == expected_size
                and frame[-1] == self.T
                and frame[-2] == self._checksum(frame)
            ):
                return frame
        return None

    def _send_force_request(self, frame, command):
        if not self.connected or not self.ser:
            return False
        try:
            with self._serial_lock:
                self.ser.reset_input_buffer()
                self.ser.write(frame)
                reply = self._read_command_reply(command, self.FORCE_REPLY_SIZE)
        except Exception as exc:
            print(f"[Serial] Force-control error on {self.port_name}: {exc}")
            self.connected = False
            return False
        # D3=1 is device-to-host and D4=0 means success.
        return reply is not None and reply[3] == 1 and reply[4] == 0

    def configure_force_control(
        self,
        initial_angles=None,
        maximum_angles=None,
        thresholds=None,
        speed=None,
        enables=None,
    ):
        """Set native grasp parameters; returns True after a successful device ACK."""
        frame = self.build_force_control_parameters_frame(
            initial_angles, maximum_angles, thresholds, speed, enables
        )
        return self._send_force_request(frame, self.FORCE_PARAMETER_CMD)

    def set_force_control(self, enabled):
        """Start or exit native force control (0x4A) and verify the device ACK."""
        frame = self._finish_frame(
            [self.H, self.FORCE_CONTROL_CMD, self.FORCE_REPLY_SIZE, 0, int(enabled), 0, self.T]
        )
        success = self._send_force_request(frame, self.FORCE_CONTROL_CMD)
        if success:
            self.force_control_active = bool(enabled)
        return success

    def start_force_control(self):
        return self.set_force_control(True)

    def stop_force_control(self):
        return self.set_force_control(False)

    def query_force_control_status(self):
        """Return six force-control motion states, or None on an invalid reply."""
        if not self.connected or not self.ser:
            return None
        frame = self._finish_frame(
            [self.H, self.FORCE_STATUS_CMD, self.FORCE_REPLY_SIZE, 0, 0, 0, self.T]
        )
        try:
            with self._serial_lock:
                self.ser.reset_input_buffer()
                self.ser.write(frame)
                reply = self._read_command_reply(
                    self.FORCE_STATUS_CMD, self.FORCE_STATUS_REPLY_SIZE
                )
        except Exception:
            return None
        if reply is None:
            return None
        return list(reply[5:11])

    def wait_for_force_control_idle(self, timeout=2.0, poll_interval=0.05):
        """Wait for the firmware's post-stop zeroing motion to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            states = self.query_force_control_status()
            if states is not None and not any(states):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(max(0.001, float(poll_interval)), remaining))

    def send_zero_position(self):
        if not self.connected or not self.ser:
            return

        # Position commands are ignored while native force control is active.
        # Exiting force mode also returns every degree of freedom to zero.
        if self.force_control_active:
            self.stop_force_control()
            return

        frame = [
            self.H,
            self.CMD,
            self.LEN,
            0x01,
            0,
            0x01,
            0,
            0x01,
            0,
            0x01,
            0,
            0x01,
            0,
            0x01,
            0,
            0x00,
            self.T,
        ]
        frame[15] = self._checksum(frame)

        try:
            with self._serial_lock:
                self.ser.write(bytes(frame))
        except Exception as e:
            print(f"[Serial] Zero-position write error on {self.port_name}: {e}")

    def send_angles(self, angles):
        if not self.connected or not self.ser:
            return

        t_r, t_b, i_b, m_b, r_b, p_b = angles
        frame = [
            self.H,
            self.CMD,
            self.LEN,
            0x01,
            t_r,
            0x01,
            t_b,
            0x01,
            i_b,
            0x01,
            m_b,
            0x01,
            r_b,
            0x01,
            p_b,
            0x00,
            self.T,
        ]
        frame[15] = self._checksum(frame)
        try:
            with self._serial_lock:
                self.ser.write(bytes(frame))
        except Exception as e:
            print(f"[Serial] Write error on {self.port_name}: {e}")
            self.connected = False

    def read_angles(self):
        """
        Query and return the 6 measured hand angles as integers:
        [thumb_rotate, thumb_bend, index_bend, middle_bend, ring_bend, pinky_bend]

        Returns None when disconnected or when no valid response is received.
        """
        if not self.connected or not self.ser:
            return None

        query = bytearray(
            [
                self.H,
                self.ANGLE_CMD,
                self.ANGLE_QUERY_LEN,
                0x00,
                0x00,
                0x00,
                self.T,
            ]
        )
        query[-2] = self._checksum(query)

        try:
            with self._serial_lock:
                self.ser.reset_input_buffer()
                self.ser.write(query)
                data = self._read_exactly(self.ANGLE_FRAME_SIZE)
        except Exception:
            return None

        if len(data) != self.ANGLE_FRAME_SIZE:
            return None
        if (
            data[0] != self.H
            or data[1] != self.ANGLE_CMD
            or data[2] not in self.ANGLE_RESPONSE_LENGTHS
            or data[3] != 0x01
            or data[-2] != self._checksum(data)
            or data[-1] != self.T
        ):
            return None

        return list(data[4:10])

    def read_tactile(self):
        """
        Reads hardware, calculates sums, updates the shared tactile buffer.
        """
        if not self.connected or not self.ser:
            return

        try:
            with self._serial_lock:
                self.ser.reset_input_buffer()
                self.ser.write(self.SENSOR_CMD)
                data = self._read_exactly(self.FRAME_SIZE)

            if len(data) == self.FRAME_SIZE:
                payload = data[10:170]
                raw_values = struct.unpack(">80H", payload)

                finger_sums = []
                for f in range(5):
                    start_idx = f * 16
                    finger_chunk = raw_values[start_idx : start_idx + 16]
                    finger_sums.append(sum(finger_chunk) / SENSOR_DIVISOR)

                update_hand_data(self.is_right, finger_sums, list(raw_values))

        except Exception:
            pass

    def close(self):
        if self.force_control_active:
            self.stop_force_control()
        self.connected = False
        with self._serial_lock:
            if self.ser and self.ser.is_open:
                try:
                    self.ser.close()
                except Exception as e:
                    print(f"[Serial] Close error on {self.port_name}: {e}")


def serial_control_loop(frame_reader, stop_event):
    left_hand = None
    right_hand = None

    if LEFT_HAND_PORT:
        left_hand = SerialHandController(LEFT_HAND_PORT, is_right=False, baudrate=BAUD_RATE)
        left_hand.connect()
    if RIGHT_HAND_PORT:
        right_hand = SerialHandController(RIGHT_HAND_PORT, is_right=True, baudrate=BAUD_RATE)
        right_hand.connect()

    rate_hz = 60.0
    period = 1.0 / rate_hz
    in_min, in_max = 0.0, 1.0
    min_deg, max_deg = 0.0, 90.0

    print("[Control] Hardware Worker started.")

    try:
        while not stop_event.is_set():
            loop_start = time.time()

            latest_frame = None
            try:
                while True:
                    latest_frame = frame_reader.frame_queue.get_nowait()
            except queue.Empty:
                pass

            if latest_frame is not None and hasattr(latest_frame, "frameMessages"):
                for fm in latest_frame.frameMessages:
                    if not hasattr(fm, "handMessage") or fm.handMessage is None:
                        continue

                    is_right = True
                    if hasattr(fm, "deviceMessage") and hasattr(fm.deviceMessage, "isRight"):
                        is_right = fm.deviceMessage.isRight

                    hand = fm.handMessage

                    def get_angle(val_name):
                        val = getattr(hand, val_name, 0.0)
                        return int(_map_to_deg(val, in_min, in_max, min_deg, max_deg))

                    angles = [
                        get_angle("thumb_rotate"),
                        get_angle("thumb_bend"),
                        get_angle("index_bend"),
                        get_angle("middle_bend"),
                        get_angle("ring_bend"),
                        get_angle("pinky_bend"),
                    ]

                    if is_right and right_hand:
                        right_hand.send_angles(angles)
                    elif (not is_right) and left_hand:
                        left_hand.send_angles(angles)

            if left_hand:
                left_hand.read_tactile()
            if right_hand:
                right_hand.read_tactile()

            elapsed = time.time() - loop_start
            if elapsed < period:
                stop_event.wait(period - elapsed)

    finally:
        if left_hand:
            left_hand.send_zero_position()
        if right_hand:
            right_hand.send_zero_position()
        if left_hand:
            left_hand.close()
        if right_hand:
            right_hand.close()
        print("[Control] Serial ports closed.")


def udp_server_loop(server_sock, stop_event):
    """
    Listens for any packet from Unity.
    Replies immediately with the shared_tactile_data (both hands).
    """
    print(f"[Server] Serving Tactile Data on UDP {SERVER_PORT}")

    try:
        while not stop_event.is_set():
            try:
                data, addr = server_sock.recvfrom(64)
            except timeout:
                continue
            except OSError as e:
                if stop_event.is_set():
                    break
                print(f"[Server] Socket error: {e}")
                break

            if not data:
                continue

            current_vals = get_shared_data()
            response_payload = struct.pack("10f", *current_vals)
            server_sock.sendto(response_payload, addr)
    finally:
        _close_socket(server_sock)
        print("[Server] UDP socket closed.")


def main():
    stop_event = threading.Event()

    sock = socket(AF_INET, SOCK_STREAM)
    try:
        sock.connect((HOST_IP, HOST_PORT))
        print("Connected to Data Server")
    except ConnectionRefusedError:
        print(f"Could not connect to {HOST_IP}:{HOST_PORT}.")
        return

    frame_read_worker_i = src.frame_read_worker(sock, stop_event=stop_event)
    frame_read_worker_t = threading.Thread(
        target=frame_read_worker_i.worker,
        name="frame-read-worker",
    )
    frame_read_worker_t.start()

    server_sock = socket(AF_INET, SOCK_DGRAM)
    server_sock.settimeout(0.5)
    server_sock.bind((SERVER_IP, SERVER_PORT))

    control_worker_t = threading.Thread(
        target=serial_control_loop,
        args=(frame_read_worker_i, stop_event),
        name="serial-control-worker",
    )
    server_worker_t = threading.Thread(
        target=udp_server_loop,
        args=(server_sock, stop_event),
        name="udp-server-worker",
    )

    control_worker_t.start()
    server_worker_t.start()

    try:
        while not stop_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Main] Ctrl+C received. Shutting down...")
    finally:
        stop_event.set()
        frame_read_worker_i.stop()
        _close_socket(sock)
        _close_socket(server_sock)

        frame_read_worker_t.join(timeout=2.0)
        control_worker_t.join(timeout=2.0)
        server_worker_t.join(timeout=2.0)
        print("[Main] Shutdown complete.")


if __name__ == "__main__":
    main()
