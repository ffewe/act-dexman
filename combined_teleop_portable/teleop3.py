import sys 
import os 
import time 
import socket 
import struct 
import argparse 
import math 
import numpy as np 
 
# --------------------------------------------------------- 
# LIB SETUP 
# --------------------------------------------------------- 
current_dir = os.path.dirname(os.path.abspath(__file__)) 
bin_dir = os.path.join(current_dir, 'bin') 
sys.path.append(bin_dir) 
if hasattr(os, 'add_dll_directory'): 
    os.add_dll_directory(bin_dir) 
os.chdir(bin_dir) 
 
import DianaApi 
 
# --------------------------------------------------------- 
# CONFIGURATION 
# --------------------------------------------------------- 
UNITY_IP = '127.0.0.1' 
CONTROL_HZ = 30.0
DATA_TIMEOUT = 0.25



# Client-owned pose mapping and conservative motion envelope.
UNI_SCAL = 3
POSITION_SCALE = 1
MAX_TRANSLATION_FROM_START = 0.30        # m
MAX_ROTATION_FROM_START = math.radians(120.0)
USER_MAX_TRANSLATION_VEL = 0.20 * UNI_SCAL       # m/s
USER_MAX_ROTATION_VEL = 0.75 * UNI_SCAL         # rad/s
USER_MAX_TRANSLATION_ACC = 0.50 * UNI_SCAL        # m/s^2
USER_MAX_ROTATION_ACC = 1.50 * UNI_SCAL          # rad/s^2
MAX_COMMAND_DT = 0.05                    # s; prevents a late loop from creating a large step
JOINT_LIMIT_TOLERANCE = math.radians(0.5)
SAFETY_CHECK_PERIOD = 0.05
MAX_SERVO_FAILURES = 3
STRICT_LIMIT_QUERY = True

SERVO_T = 1.0 / CONTROL_HZ
SERVO_AH_T = 0.04
SERVO_GAIN = 300
SERVO_SCALE = 1.0

LEFT_CONFIG = { 
    'ip': '192.168.11.60', 
    'unity_port': 5005, 
    'rpy_offset': [1.0409, -0.71191, -2.7761], 
    'r_offset': [1, 0, 0, 1] 
} 
RIGHT_CONFIG = { 
    'ip': '192.168.11.61', 
    'unity_port': 5006, 
    'rpy_offset': [1.0409, -0.71191, 0.36549], 
    'r_offset': [1, 0, 0, 1] 
} 

# --------------------------------------------------------- 
# MATH HELPERS
# --------------------------------------------------------- 
def quat_mult(q1, q2):
    """Return q1 * q2 in [x, y, z, w] order."""
    x1, y1, z1, w1 = np.asarray(q1, dtype=np.float64)
    x2, y2, z2, w2 = np.asarray(q2, dtype=np.float64)
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dtype=np.float64)


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    magnitude = np.linalg.norm(q)
    if magnitude < 1e-9:
        raise ValueError("invalid zero-length quaternion")
    return q / magnitude


def quat_inverse(q):
    q = normalize_quat(q)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_from_rotvec(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-9:
        return normalize_quat(np.array([
            0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2], 1.0]))
    scale = math.sin(0.5 * angle) / angle
    return np.array([
        rotvec[0] * scale,
        rotvec[1] * scale,
        rotvec[2] * scale,
        math.cos(0.5 * angle),
    ], dtype=np.float64)


def quat_to_rotvec(q):
    q = normalize_quat(q)
    if q[3] < 0.0:
        q = -q
    vector_norm = np.linalg.norm(q[:3])
    if vector_norm < 1e-9:
        return 2.0 * q[:3]
    angle = 2.0 * math.atan2(vector_norm, max(0.0, q[3]))
    return q[:3] * (angle / vector_norm)


def quat_rotate_vector(q, vector):
    vector_q = np.array([vector[0], vector[1], vector[2], 0.0], dtype=np.float64)
    return quat_mult(quat_mult(normalize_quat(q), vector_q), quat_inverse(q))[:3]


def quat_from_euler_xyz(euler):
    x, y, z = np.asarray(euler, dtype=np.float64) * 0.5
    qx = np.array([math.sin(x), 0.0, 0.0, math.cos(x)])
    qy = np.array([0.0, math.sin(y), 0.0, math.cos(y)])
    qz = np.array([0.0, 0.0, math.sin(z), math.cos(z)])
    return normalize_quat(quat_mult(qz, quat_mult(qy, qx)))


def clamp_vector_norm(value, maximum):
    value = np.asarray(value, dtype=np.float64)
    magnitude = np.linalg.norm(value)
    if maximum <= 0.0 or magnitude <= maximum or magnitude < 1e-12:
        return value.copy()
    return value * (maximum / magnitude)


def move_towards_vector(current, target, max_delta):
    delta = np.asarray(target, dtype=np.float64) - np.asarray(current, dtype=np.float64)
    distance = np.linalg.norm(delta)
    if distance <= max_delta or distance < 1e-12:
        return np.asarray(target, dtype=np.float64).copy()
    return np.asarray(current, dtype=np.float64) + delta * (max_delta / distance)


def limited_step(error, current_velocity, max_velocity, max_acceleration, dt):
    """Return an acceleration-limited step and updated velocity."""
    error = np.asarray(error, dtype=np.float64)
    distance = np.linalg.norm(error)
    stopping_tolerance = max(1e-9, 0.5 * max_acceleration * dt * dt)

    if (distance <= stopping_tolerance and
            np.linalg.norm(current_velocity) <= max_acceleration * dt):
        return np.zeros_like(error), np.zeros_like(error)

    if distance < 1e-12:
        desired_velocity = np.zeros_like(error)
    else:
        stopping_speed = math.sqrt(max(0.0, 2.0 * max_acceleration * distance))
        desired_speed = min(max_velocity, stopping_speed)
        desired_velocity = error * (desired_speed / distance)

    velocity = move_towards_vector(
        current_velocity, desired_velocity, max_acceleration * dt)
    step = velocity * dt
    return step, velocity


def clamp_rotation_from_start(start_q, target_q, maximum_angle):
    delta_q = quat_mult(target_q, quat_inverse(start_q))
    delta_rotvec = quat_to_rotvec(delta_q)
    delta_rotvec = clamp_vector_norm(delta_rotvec, maximum_angle)
    return normalize_quat(quat_mult(quat_from_rotvec(delta_rotvec), start_q))

class RobotArm: 
    def __init__(self, name, config): 
        self.name = name 
        self.ip = config['ip'] 
        self.port = config['unity_port'] 
        self.rpy_offset_vals = config['rpy_offset'] 
        self.r_offset = config['r_offset'] 
         
        self.sock = None
        self.joint_count = 7
        self.limits = {}
        self.start_pose = np.zeros(6, dtype=np.float64)
        self.cmd_pose = np.zeros(6, dtype=np.float64)
        self.cmd_position = np.zeros(3, dtype=np.float64)
        self.cmd_rotation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.q_robot_start = self.cmd_rotation.copy()
        self.linear_velocity = np.zeros(3, dtype=np.float64)
        self.angular_velocity = np.zeros(3, dtype=np.float64)

        self.q_base_inv = None  
        self.q_tool = None  

        self.initialized_offset = False 
        self.unity_start_pos_rob_frame = None 
        self.unity_start_rotation = None
        self.relative_rotation_mapping = False
        self.last_packet_ts = time.monotonic()
        self.last_pose_wait_report_ts = 0.0
        self.last_command_ts = None
        self.last_safety_check_ts = 0.0
        self.fault_latched = False
        self.servo_failures = 0
         
        self.init_robot() 
        self.init_para() 
        self.init_socket() 
  
    def init_robot(self):
        print(f"[{self.name}] Connecting to {self.ip}...")
        DianaApi.initSrv((self.ip, 0, 0, 0, 0, 0))

        reported_joint_count = DianaApi.getJointCount(ipAddress=self.ip)
        if reported_joint_count > 0:
            self.joint_count = reported_joint_count

        try:
            self.query_robot_limits()
        except Exception as exc:
            print(f"[{self.name}] Limit query failed: {exc}")
            if STRICT_LIMIT_QUERY:
                DianaApi.destroySrv(self.ip)
                raise RuntimeError(f"[{self.name}] refusing control without verified limits") from exc
            self.use_fallback_cartesian_limits()

        print(f"[{self.name}] Ready with read-only safety limits.")

    def read_array_limit(self, function_name):
        function = getattr(DianaApi, function_name)
        values = [0.0] * self.joint_count
        if not function(values, ipAddress=self.ip):
            raise RuntimeError(f"{function_name} returned failure")
        result = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(result)) or np.any(result <= 0.0):
            raise RuntimeError(f"{function_name} returned invalid values")
        return result

    def read_position_range(self, function_name):
        function = getattr(DianaApi, function_name)
        lower = [0.0] * self.joint_count
        upper = [0.0] * self.joint_count
        if not function(lower, upper, ipAddress=self.ip):
            raise RuntimeError(f"{function_name} returned failure")
        lower = np.asarray(lower, dtype=np.float64)
        upper = np.asarray(upper, dtype=np.float64)
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise RuntimeError(f"{function_name} returned non-finite values")
        return lower, upper

    def read_cartesian_limit(self, function_name):
        result = getattr(DianaApi, function_name)(ipAddress=self.ip)
        if not isinstance(result, tuple) or len(result) < 2 or not result[0]:
            raise RuntimeError(f"{function_name} returned failure")
        value = float(result[1])
        if not math.isfinite(value) or value <= 0.0:
            raise RuntimeError(f"{function_name} returned invalid value {value}")
        return value

    def query_robot_limits(self):
        mech_pos_min, mech_pos_max = self.read_position_range(
            'getMechanicalJointsPositionRange')
        configured_pos_min, configured_pos_max = self.read_position_range(
            'getJointsPositionRange')
        soft_pos_min, soft_pos_max = self.read_position_range(
            'getJointsSoftLimitRange')

        mech_joint_vel = self.read_array_limit('getMechanicalMaxJointsVel')
        mech_joint_acc = self.read_array_limit('getMechanicalMaxJointsAcc')
        configured_joint_vel = self.read_array_limit('getMaxJointsVel')
        configured_joint_acc = self.read_array_limit('getMaxJointsAcc')

        mechanical_cart = DianaApi.getMechanicalMaxCartVelAcc(ipAddress=self.ip)
        if not isinstance(mechanical_cart, tuple) or len(mechanical_cart) != 5 or not mechanical_cart[0]:
            raise RuntimeError("getMechanicalMaxCartVelAcc returned failure")
        mech_trans_vel, mech_rot_vel, mech_trans_acc, mech_rot_acc = map(
            float, mechanical_cart[1:])
        if not all(math.isfinite(v) and v > 0.0 for v in mechanical_cart[1:]):
            raise RuntimeError("getMechanicalMaxCartVelAcc returned invalid values")

        configured_trans_vel = self.read_cartesian_limit('getMaxCartTranslationVel')
        configured_rot_vel = self.read_cartesian_limit('getMaxCartRotationVel')
        configured_trans_acc = self.read_cartesian_limit('getMaxCartTranslationAcc')
        configured_rot_acc = self.read_cartesian_limit('getMaxCartRotationAcc')

        effective_pos_min = np.maximum.reduce(
            [mech_pos_min, configured_pos_min, soft_pos_min])
        effective_pos_max = np.minimum.reduce(
            [mech_pos_max, configured_pos_max, soft_pos_max])
        if np.any(effective_pos_min >= effective_pos_max):
            raise RuntimeError("joint position limit intersection is empty")

        self.limits = {
            'mechanical_joint_pos_min': mech_pos_min,
            'mechanical_joint_pos_max': mech_pos_max,
            'configured_joint_pos_min': configured_pos_min,
            'configured_joint_pos_max': configured_pos_max,
            'soft_joint_pos_min': soft_pos_min,
            'soft_joint_pos_max': soft_pos_max,
            'effective_joint_pos_min': effective_pos_min,
            'effective_joint_pos_max': effective_pos_max,
            'mechanical_joint_vel': mech_joint_vel,
            'mechanical_joint_acc': mech_joint_acc,
            'configured_joint_vel': configured_joint_vel,
            'configured_joint_acc': configured_joint_acc,
            'effective_joint_vel': np.minimum(mech_joint_vel, configured_joint_vel),
            'effective_joint_acc': np.minimum(mech_joint_acc, configured_joint_acc),
            'mechanical_cart': np.array(
                [mech_trans_vel, mech_rot_vel, mech_trans_acc, mech_rot_acc]),
            'configured_cart': np.array([
                configured_trans_vel, configured_rot_vel,
                configured_trans_acc, configured_rot_acc]),
        }

        self.max_translation_vel = min(
            USER_MAX_TRANSLATION_VEL, mech_trans_vel, configured_trans_vel)
        self.max_rotation_vel = min(
            USER_MAX_ROTATION_VEL, mech_rot_vel, configured_rot_vel)
        self.max_translation_acc = min(
            USER_MAX_TRANSLATION_ACC, mech_trans_acc, configured_trans_acc)
        self.max_rotation_acc = min(
            USER_MAX_ROTATION_ACC, mech_rot_acc, configured_rot_acc)

        self.print_robot_limits()

    def use_fallback_cartesian_limits(self):
        self.max_translation_vel = USER_MAX_TRANSLATION_VEL
        self.max_rotation_vel = USER_MAX_ROTATION_VEL
        self.max_translation_acc = USER_MAX_TRANSLATION_ACC
        self.max_rotation_acc = USER_MAX_ROTATION_ACC
        self.limits = {}

    def print_robot_limits(self):
        def values(array):
            return np.array2string(np.asarray(array), precision=4, separator=', ')

        print(f"[{self.name}] Mechanical joint position min/max [rad]:")
        print(f"  {values(self.limits['mechanical_joint_pos_min'])}")
        print(f"  {values(self.limits['mechanical_joint_pos_max'])}")
        print(f"[{self.name}] Configured joint position min/max [rad]:")
        print(f"  {values(self.limits['configured_joint_pos_min'])}")
        print(f"  {values(self.limits['configured_joint_pos_max'])}")
        print(f"[{self.name}] Soft joint position min/max [rad]:")
        print(f"  {values(self.limits['soft_joint_pos_min'])}")
        print(f"  {values(self.limits['soft_joint_pos_max'])}")
        print(f"[{self.name}] Effective joint position min/max [rad]:")
        print(f"  {values(self.limits['effective_joint_pos_min'])}")
        print(f"  {values(self.limits['effective_joint_pos_max'])}")
        print(f"[{self.name}] Mechanical/configured joint velocity [rad/s]:")
        print(f"  mech={values(self.limits['mechanical_joint_vel'])}")
        print(f"  cfg ={values(self.limits['configured_joint_vel'])}")
        print(f"[{self.name}] Mechanical/configured joint acceleration [rad/s^2]:")
        print(f"  mech={values(self.limits['mechanical_joint_acc'])}")
        print(f"  cfg ={values(self.limits['configured_joint_acc'])}")
        print(f"[{self.name}] Cartesian mechanical [m/s, rad/s, m/s^2, rad/s^2]: "
              f"{values(self.limits['mechanical_cart'])}")
        print(f"[{self.name}] Cartesian configured [m/s, rad/s, m/s^2, rad/s^2]: "
              f"{values(self.limits['configured_cart'])}")
        print(f"[{self.name}] Local command caps: "
              f"v={self.max_translation_vel:.3f} m/s, "
              f"w={self.max_rotation_vel:.3f} rad/s, "
              f"a={self.max_translation_acc:.3f} m/s^2, "
              f"alpha={self.max_rotation_acc:.3f} rad/s^2")
 
    def init_para(self): 
        initial_pose = [0.0] * 6 
        if not DianaApi.getTcpPos(initial_pose, ipAddress=self.ip):
            raise RuntimeError(f"[{self.name}] getTcpPos failed")

        self.start_pose = np.asarray(initial_pose, dtype=np.float64)
        self.cmd_pose = self.start_pose.copy()
        self.cmd_position = self.start_pose[:3].copy()
        self.cmd_rotation = quat_from_rotvec(self.start_pose[3:6])
        self.q_robot_start = self.cmd_rotation.copy()
        self.linear_velocity.fill(0.0)
        self.angular_velocity.fill(0.0)

        # Bases
        self.q_base_inv = quat_inverse(quat_from_euler_xyz(self.rpy_offset_vals))
        self.q_tool = normalize_quat(self.r_offset)
 
    def init_socket(self): 
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) 
        self.sock.setblocking(False) 
        self.send_handshake() 
 
    def send_handshake(self): 
        try: 
            self.sock.sendto(b'CONNECT', (UNITY_IP, self.port)) 
        except OSError as exc: 
            print(f"[{self.name}] Handshake failed: {exc}")

    def send_status(self, status):
        """Send a supervisory status message to the matching Unity pose port."""
        try:
            self.sock.sendto(str(status).encode('ascii'), (UNITY_IP, self.port))
        except OSError as exc:
            print(f"[{self.name}] Status send failed: {exc}")
  
    def begin_control(self, unity_position, unity_rotation, timestamp):
        self.init_para()
        self.unity_start_pos_rob_frame = np.asarray(unity_position, dtype=np.float64)
        self.unity_start_rotation = normalize_quat(unity_rotation)
        self.initialized_offset = True
        self.last_command_ts = timestamp
        self.last_safety_check_ts = 0.0
        self.servo_failures = 0
        print(f"[{self.name}] Input aligned to current robot pose; clamped control ready.")

    def reset_taring_state(self):
        self.initialized_offset = False 
        self.unity_start_pos_rob_frame = None 
        self.unity_start_rotation = None
        self.last_command_ts = None
        self.linear_velocity.fill(0.0)
        self.angular_velocity.fill(0.0)

    def stop_motion(self, reason, latch_fault=False):
        print(f"[{self.name}] STOP: {reason}")
        try:
            DianaApi.stop(self.ip)
        except Exception as exc:
            print(f"[{self.name}] stop() failed: {exc}")
        self.reset_taring_state()
        self.fault_latched = self.fault_latched or latch_fault

    def check_runtime_safety(self, timestamp):
        if timestamp - self.last_safety_check_ts < SAFETY_CHECK_PERIOD:
            return True

        self.last_safety_check_ts = timestamp

        require_error = getattr(DianaApi, 'requireHandlingError', None)
        if require_error is not None:
            pending_error = require_error(ipAddress=self.ip)
            if isinstance(pending_error, tuple) and pending_error[0]:
                self.stop_motion(
                    f"controller error requires handling: {pending_error[1]}", True)
                return False

        if not self.limits:
            return True

        joints = [0.0] * self.joint_count
        if not DianaApi.getJointPos(joints, ipAddress=self.ip):
            self.stop_motion("joint position feedback unavailable", True)
            return False
        joints = np.asarray(joints, dtype=np.float64)

        lower = self.limits['effective_joint_pos_min']
        upper = self.limits['effective_joint_pos_max']
        outside = (joints < lower - JOINT_LIMIT_TOLERANCE) | \
                  (joints > upper + JOINT_LIMIT_TOLERANCE)
        if np.any(outside):
            indices = np.flatnonzero(outside).tolist()
            self.stop_motion(f"joint position limit violation at indices {indices}", True)
            return False

        joint_velocities = [0.0] * self.joint_count
        if not DianaApi.getJointAngularVel(joint_velocities, ipAddress=self.ip):
            self.stop_motion("joint velocity feedback unavailable", True)
            return False
        joint_velocities = np.abs(np.asarray(joint_velocities, dtype=np.float64))
        velocity_limit = self.limits['effective_joint_vel']
        velocity_violation = joint_velocities > velocity_limit * 1.05
        if np.any(velocity_violation):
            indices = np.flatnonzero(velocity_violation).tolist()
            self.stop_motion(f"joint velocity limit violation at indices {indices}", True)
            return False

        return True

    def build_target_pose(self, unpacked):
        u_px, u_py, u_pz = unpacked[0:3]
        u_qx, u_qy, u_qz, u_qw = unpacked[3:7]

        raw_unity_pos = np.array([u_pz, -u_px, u_py], dtype=np.float64)
        unity_position = quat_rotate_vector(self.q_base_inv, raw_unity_pos)

        q_input = normalize_quat(np.array(
            [-u_qz, u_qx, -u_qy, u_qw], dtype=np.float64))
        q_target = normalize_quat(quat_mult(
            quat_mult(self.q_base_inv, q_input), self.q_tool))
        return unity_position, q_target

    def clamp_target_pose(self, unity_position, q_target):
        translation = (
            np.asarray(unity_position) - self.unity_start_pos_rob_frame) * POSITION_SCALE
        translation = clamp_vector_norm(translation, MAX_TRANSLATION_FROM_START)
        target_position = self.start_pose[:3] + translation
        if self.relative_rotation_mapping:
            rotation_delta = quat_mult(
                q_target, quat_inverse(self.unity_start_rotation))
            q_target = normalize_quat(quat_mult(
                rotation_delta, self.q_robot_start))
        target_rotation = clamp_rotation_from_start(
            self.q_robot_start, q_target, MAX_ROTATION_FROM_START)
        return target_position, target_rotation

    def advance_command(self, target_position, target_rotation, dt):
        position_error = np.asarray(target_position) - self.cmd_position
        position_step, self.linear_velocity = limited_step(
            position_error,
            self.linear_velocity,
            self.max_translation_vel,
            self.max_translation_acc,
            dt)
        self.cmd_position += position_step

        bounded_position_delta = clamp_vector_norm(
            self.cmd_position - self.start_pose[:3], MAX_TRANSLATION_FROM_START)
        bounded_position = self.start_pose[:3] + bounded_position_delta
        if not np.allclose(bounded_position, self.cmd_position, atol=1e-12):
            self.linear_velocity.fill(0.0)
            self.cmd_position = bounded_position

        rotation_error_q = quat_mult(target_rotation, quat_inverse(self.cmd_rotation))
        rotation_error = quat_to_rotvec(rotation_error_q)
        rotation_step, self.angular_velocity = limited_step(
            rotation_error,
            self.angular_velocity,
            self.max_rotation_vel,
            self.max_rotation_acc,
            dt)
        step_q = quat_from_rotvec(rotation_step)
        self.cmd_rotation = normalize_quat(quat_mult(step_q, self.cmd_rotation))
        bounded_rotation = clamp_rotation_from_start(
            self.q_robot_start, self.cmd_rotation, MAX_ROTATION_FROM_START)
        clamp_delta_q = quat_mult(bounded_rotation, quat_inverse(self.cmd_rotation))
        clamp_angle = np.linalg.norm(quat_to_rotvec(clamp_delta_q))
        if clamp_angle > 1e-9:
            self.angular_velocity.fill(0.0)
            self.cmd_rotation = bounded_rotation

        self.cmd_pose[:3] = self.cmd_position
        self.cmd_pose[3:6] = quat_to_rotvec(self.cmd_rotation)

    def send_servo_command(self):
        result = DianaApi.servoL_ex(
            self.cmd_pose.tolist(),
            ipAddress=self.ip,
            t=SERVO_T,
            ah_t=SERVO_AH_T,
            gain=SERVO_GAIN,
            scale=SERVO_SCALE,
            realiable=False)
        #print(f"[{self.name}] servoL_ex return: {result}", flush=True)

        if result is False:
            self.servo_failures += 1
            print(f"[{self.name}] servoL_ex failure "
                  f"{self.servo_failures}/{MAX_SERVO_FAILURES}")
            if self.servo_failures >= MAX_SERVO_FAILURES:
                self.stop_motion("repeated servoL_ex failures", True)
        else:
            self.servo_failures = 0

    def update(self): 
        try: 
            t_now = time.monotonic()
            if self.initialized_offset and (t_now - self.last_packet_ts) > DATA_TIMEOUT:
                self.stop_motion(f"pose timeout over {DATA_TIMEOUT:.2f}s")
  
            packet = None 
            while True: 
                try: 
                    data, _ = self.sock.recvfrom(128) 
                    packet = data 
                except BlockingIOError: break 
                except socket.error: break 
              
            if packet is None or len(packet) != 28:
                if (
                    not self.initialized_offset
                    and t_now - self.last_pose_wait_report_ts >= 2.0
                ):
                    print(
                        f"[{self.name}] Waiting for valid Quest pose packets "
                        f"on UDP {self.port}."
                    )
                    self.last_pose_wait_report_ts = t_now
                return

            if self.fault_latched:
                return

            self.last_packet_ts = t_now 
  
            unpacked = struct.unpack('<7f', packet) 
            if not all(math.isfinite(value) for value in unpacked):
                return

            unity_position, q_target = self.build_target_pose(unpacked)

            if not self.initialized_offset:
                self.begin_control(unity_position, q_target, t_now)
                return

            #if not self.check_runtime_safety(t_now):
                #return

            dt = min(max(t_now - self.last_command_ts, 1e-4), MAX_COMMAND_DT)
            self.last_command_ts = t_now
            target_position, target_rotation = self.clamp_target_pose(
                unity_position, q_target)
            self.advance_command(target_position, target_rotation, dt)
            self.send_servo_command()

        except Exception as exc:
            self.stop_motion(f"unhandled control exception: {exc}", True)
  
    def cleanup(self):  
        try: 
            DianaApi.stop(self.ip) 
            DianaApi.destroySrv(self.ip) 
            if self.sock is not None:
                self.sock.close() 
        except Exception as exc:
            print(f"[{self.name}] Cleanup error: {exc}")

if __name__ == "__main__": 
    parser = argparse.ArgumentParser() 
    parser.add_argument('-l', '--left', action='store_true') 
    parser.add_argument('-r', '--right', action='store_true') 
    args = parser.parse_args() 
 
    active_robots = []
    if not args.left and not args.right:
        args.left = True
        args.right = True

    try:
        if args.left:
            active_robots.append(RobotArm("LEFT", LEFT_CONFIG))
        if args.right:
            active_robots.append(RobotArm("RIGHT", RIGHT_CONFIG))

        print(f"--- CLAMPED TELEOP CLIENT RUNNING ({CONTROL_HZ:.0f} Hz) ---")
        last_handshake = time.monotonic()
        target_period = 1.0 / CONTROL_HZ
        next_tick = time.monotonic()

        while True:
            for robot in active_robots:
                robot.update()

            now = time.monotonic()
            if now - last_handshake > 2.0:
                for robot in active_robots:
                    robot.send_handshake()
                last_handshake = now

            next_tick += target_period
            sleep_duration = next_tick - time.monotonic()
            if sleep_duration > 0.0:
                time.sleep(sleep_duration)
            elif -sleep_duration > target_period:
                next_tick = time.monotonic()

    except KeyboardInterrupt:
        print("Stopping teleoperation.")
    finally:
        for robot in active_robots:
            robot.cleanup()
