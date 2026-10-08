import csv
from pathlib import Path
import csv
import socket
import struct
import tempfile
import threading
import unittest
from unittest import mock

import bare_hand_combined_teleop as bare
import combined_teleop as base
import connect2


class FakeSerial:
    def __init__(self, replies=b""):
        self.replies = bytearray(replies)
        self.writes = []
        self.timeout = 0.05
        self.is_open = True

    def reset_input_buffer(self):
        pass

    def write(self, data):
        self.writes.append(bytes(data))

    def read(self, size):
        data = bytes(self.replies[:size])
        del self.replies[:size]
        return data

    def close(self):
        self.is_open = False


class NativeForceProtocolTests(unittest.TestCase):
    def make_controller(self, replies=b""):
        controller = connect2.SerialHandController("COM1", is_right=False)
        controller.ser = FakeSerial(replies)
        controller.connected = True
        return controller

    @staticmethod
    def reply(command, status=0):
        frame = bytearray([0x5A, command, 0x07, 0x01, status, 0x00, 0x5D])
        frame[-2] = sum(frame[1:-2]) & 0xFF
        return bytes(frame)

    def test_force_parameter_frame_matches_protocol_v15(self):
        controller = self.make_controller()
        frame = controller.build_force_control_parameters_frame(
            [90, 0, 0, 0, 0, 0],
            [90, 50, 58, 90, 90, 90],
            [10 + 10, 20, 256, 900, 1000],
            speed=100,
        )

        self.assertEqual(len(frame), 0x28)
        self.assertEqual(frame[:8], bytes.fromhex("5A 40 28 00 01 64 5A 5A"))
        self.assertEqual(frame[8:14], bytes.fromhex("01 64 00 32 00 14"))
        self.assertEqual(frame[14:20], bytes.fromhex("01 64 00 3A 00 14"))
        self.assertEqual(frame[20:26], bytes.fromhex("01 64 00 5A 01 00"))
        self.assertEqual(frame[26:32], bytes.fromhex("01 64 00 5A 03 84"))
        self.assertEqual(frame[32:38], bytes.fromhex("01 64 00 5A 03 E8"))
        self.assertEqual(frame[-2], sum(frame[1:-2]) & 0xFF)
        self.assertEqual(frame[-1], 0x5D)

    def test_configure_and_start_require_success_replies(self):
        replies = self.reply(0x40) + self.reply(0x4A)
        controller = self.make_controller(replies)

        self.assertTrue(
            controller.configure_force_control(
                [90, 0, 0, 0, 0, 0], [90] * 6, [900] * 5, speed=120
            )
        )
        self.assertTrue(controller.start_force_control())
        self.assertTrue(controller.force_control_active)
        self.assertEqual(controller.ser.writes[1][:5], bytes.fromhex("5A 4A 07 00 01"))

    def test_failed_reply_does_not_activate_force_control(self):
        controller = self.make_controller(self.reply(0x4A, status=1))
        self.assertFalse(controller.start_force_control())
        self.assertFalse(controller.force_control_active)

    def test_force_parameter_validation(self):
        controller = self.make_controller()
        with self.assertRaises(ValueError):
            controller.build_force_control_parameters_frame(
                [0] * 6, [90] * 6, [19] * 5, speed=120
            )

    def test_controller_defaults_are_selected_by_side(self):
        original_left = connect2.LEFT_FORCE_CONTROL_THRESHOLDS
        original_right = connect2.RIGHT_FORCE_CONTROL_THRESHOLDS
        try:
            connect2.LEFT_FORCE_CONTROL_THRESHOLDS = (100,) * 5
            connect2.RIGHT_FORCE_CONTROL_THRESHOLDS = (200,) * 5
            left_frame = self.make_controller().build_force_control_parameters_frame()
            right = connect2.SerialHandController("COM2", is_right=True)
            right_frame = right.build_force_control_parameters_frame()
        finally:
            connect2.LEFT_FORCE_CONTROL_THRESHOLDS = original_left
            connect2.RIGHT_FORCE_CONTROL_THRESHOLDS = original_right

        self.assertEqual(left_frame[12:14], bytes.fromhex("00 64"))
        self.assertEqual(right_frame[12:14], bytes.fromhex("00 C8"))


class CameraConfigurationTests(unittest.TestCase):
    class FakeFrame:
        def __init__(self, shape=(9, 12, 3)):
            self.shape = shape

        def __getitem__(self, _key):
            return CameraConfigurationTests.FakeFrame(
                (self.shape[0] - self.shape[0] // 3, self.shape[1], self.shape[2])
            )

        def copy(self):
            return self

    class FakeCv2:
        IMWRITE_JPEG_QUALITY = 1
        INTER_AREA = 2

        def __init__(self):
            self.paths = []
            self.images = []
            self.options = []
            self.resize_sizes = []

        def resize(self, frame, size, interpolation):
            self.resize_sizes.append((size, interpolation))
            return CameraConfigurationTests.FakeFrame(
                (size[1], size[0], frame.shape[2])
            )

        def imwrite(self, path, frame, options):
            self.paths.append(Path(path))
            self.images.append(frame)
            self.options.append(options)
            return True

    def test_zed_mini_uses_hd1080_at_30_fps(self):
        resolution = object()
        depth_mode = object()

        class FakeSl:
            class RESOLUTION:
                HD1080 = resolution

            class DEPTH_MODE:
                NONE = depth_mode

        class FakeInitParameters:
            pass

        init_params = FakeInitParameters()
        bare.Zed720CameraStreamer.configure_init_parameters(FakeSl, init_params)

        self.assertIs(init_params.camera_resolution, resolution)
        self.assertEqual(init_params.camera_fps, 30)
        self.assertIs(init_params.depth_mode, depth_mode)

    def test_finish_recording_writes_one_reduced_image_per_csv_token(self):
        started = threading.Event()
        started.set()
        synchronizer = bare.RecordingFrameSynchronizer()
        with tempfile.TemporaryDirectory() as temp_dir:
            frame_directory = Path(temp_dir) / "recording_frames"
            camera = bare.Zed720CameraStreamer(
                5000,
                threading.Event(),
                frame_directory=frame_directory,
                frame_start_event=started,
                frame_synchronizer=synchronizer,
            )
            camera.cv2 = self.FakeCv2()
            camera._start_frame_workers()
            try:
                for _index in range(12):
                    synchronizer.request_frame()
                    camera._write_video_frame(self.FakeFrame())

                path, was_created = camera.finish_recording()

                self.assertEqual(path, frame_directory)
                self.assertTrue(was_created)
                self.assertEqual(camera.frames_written, 12)
                self.assertEqual(len(camera.cv2.paths), 12)
                self.assertEqual(
                    camera.cv2.paths[0], frame_directory / "frame_000001.jpg"
                )
                self.assertEqual(camera.cv2.images[0].shape, (3, 6, 3))
                self.assertEqual(camera.cv2.options[0], [1, 80])
                self.assertIsNone(camera.frame_directory)
                self.assertFalse(started.is_set())
                self.assertIsNone(camera.frame_writer_error)
            finally:
                camera.stop()


class FingerPacketTests(unittest.TestCase):
    def packet(self, side_id=0, angles=(0.0, 10.0, 20.0, 30.0, 40.0, 90.0)):
        return bare.FINGER_PACKET.pack(
            bare.FINGER_MAGIC,
            bare.FINGER_VERSION,
            side_id,
            0,
            *angles,
        )

    def test_accepts_valid_left_packet(self):
        self.assertEqual(
            bare.QuestHandSubsystem.decode_packet(self.packet(), "left"),
            [0.0, 10.0, 20.0, 30.0, 40.0, 90.0],
        )

    def test_rejects_wrong_side(self):
        self.assertIsNone(
            bare.QuestHandSubsystem.decode_packet(self.packet(side_id=1), "left")
        )

    def test_rejects_bad_magic_version_and_reserved_field(self):
        angles = (0.0,) * 6
        for header in (
            (b"NOPE", bare.FINGER_VERSION, 0, 0),
            (bare.FINGER_MAGIC, bare.FINGER_VERSION + 1, 0, 0),
            (bare.FINGER_MAGIC, bare.FINGER_VERSION, 0, 1),
        ):
            with self.subTest(header=header):
                data = bare.FINGER_PACKET.pack(*header, *angles)
                self.assertIsNone(
                    bare.QuestHandSubsystem.decode_packet(data, "left")
                )

    def test_rejects_nonfinite_out_of_range_and_wrong_size(self):
        for bad_value in (float("nan"), float("inf"), -0.01, 90.01):
            with self.subTest(value=bad_value):
                angles = (bad_value, 0.0, 0.0, 0.0, 0.0, 0.0)
                self.assertIsNone(
                    bare.QuestHandSubsystem.decode_packet(
                        self.packet(angles=angles), "left"
                    )
                )
        self.assertIsNone(
            bare.QuestHandSubsystem.decode_packet(self.packet()[:-1], "left")
        )

    def test_python_and_unity_packet_layout_is_32_bytes(self):
        self.assertEqual(bare.FINGER_PACKET.size, 32)
        self.assertEqual(struct.calcsize("<4sBBH6f"), 32)

    def test_robot_command_fixes_thumb_rotation_at_90(self):
        self.assertEqual(
            bare.QuestHandSubsystem.build_robot_command(
                [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
            ),
            [90, 10, 20, 30, 40, 50],
        )
        self.assertEqual(
            bare.QuestHandSubsystem.build_robot_command(
                [45.0, 11.0, 21.0, 31.0, 41.0, 51.0]
            ),
            [90, 11, 21, 31, 41, 51],
        )


class TrackingLossTests(unittest.TestCase):
    def make_hands(self):
        enabled = threading.Event()
        enabled.set()
        loss = threading.Event()
        hands = bare.QuestHandSubsystem(
            bare.parse_args([]),
            ["left", "right"],
            threading.Event(),
            recording_loss_event=loss,
            teleop_enabled_event=enabled,
        )
        return hands, enabled, loss

    def test_does_not_trigger_before_both_hands_have_been_active(self):
        hands, enabled, loss = self.make_hands()
        hands._update_combined_tracking_state()
        hands.command_active["left"] = True
        hands._update_combined_tracking_state()
        hands.command_active["left"] = False
        hands._update_combined_tracking_state()

        self.assertFalse(loss.is_set())
        self.assertTrue(enabled.is_set())

    def test_both_hands_lost_pauses_teleop_and_signals_recording(self):
        hands, enabled, loss = self.make_hands()
        hands.command_active.update(left=True, right=True)
        hands._update_combined_tracking_state()
        hands.command_active["left"] = False
        hands._update_combined_tracking_state()
        self.assertFalse(loss.is_set())

        hands.command_active["right"] = False
        hands._update_combined_tracking_state()

        self.assertTrue(loss.is_set())
        self.assertFalse(enabled.is_set())
        self.assertTrue(hands.recording_loss_reported)


class RecordingDecisionTests(unittest.TestCase):
    def test_default_session_paths_use_episode_timestamp_scheme(self):
        with mock.patch.object(bare, "datetime") as clock:
            clock.now.return_value.strftime.return_value = "20260822_155412"
            self.assertEqual(
                bare.session_recording_path("", 0),
                Path(bare.SCRIPT_DIR)
                / "recordings"
                / "episode_20260822_155412.hdf5",
            )
            self.assertEqual(
                bare.session_recording_path("", 3).name,
                "episode_20260822_155412.hdf5",
            )

    def test_duplicate_end_packet_is_ignored(self):
        args = bare.parse_args([])
        hands = bare.QuestHandSubsystem(args, ["left", "right"], threading.Event())
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            receiver.bind(("127.0.0.1", 0))
            receiver.setblocking(False)
            hands.record_decision_socket = receiver
            sender.sendto(b"END:7", receiver.getsockname())
            self.assertEqual(hands.poll_recording_messages(), ["END"])
            sender.sendto(b"END:7", receiver.getsockname())
            self.assertEqual(hands.poll_recording_messages(), [])
        finally:
            sender.close()
            receiver.close()

    def test_decision_is_not_lost_when_end_packet_was_missed(self):
        args = bare.parse_args([])
        hands = bare.QuestHandSubsystem(
            args,
            ["left", "right"],
            threading.Event(),
        )
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            receiver.bind(("127.0.0.1", 0))
            receiver.setblocking(False)
            hands.record_decision_socket = receiver
            sender.sendto(b"DISCARD:7", receiver.getsockname())
            self.assertEqual(hands.poll_recording_messages(), ["DISCARD"])
            sender.sendto(b"DISCARD:7", receiver.getsockname())
            self.assertEqual(hands.poll_recording_messages(), [])
        finally:
            sender.close()
            receiver.close()

    def test_decision_is_accepted_when_end_token_differs(self):
        args = bare.parse_args([])
        hands = bare.QuestHandSubsystem(args, ["left", "right"], threading.Event())
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            receiver.bind(("127.0.0.1", 0))
            receiver.setblocking(False)
            hands.record_decision_socket = receiver
            hands.record_decision_waiting_token = "1"
            sender.sendto(b"SAVE:2", receiver.getsockname())
            self.assertEqual(hands.poll_recording_messages(), ["SAVE"])
        finally:
            sender.close()
            receiver.close()

    def test_session_paths_are_distinct(self):
        first = bare.session_recording_path("captures/session.csv", 0)
        second = bare.session_recording_path("captures/session.csv", 1)
        third = bare.session_recording_path("captures/session.csv", 2)

        self.assertEqual(first.name, "session.hdf5")
        self.assertEqual(second.name, "session_session1.hdf5")
        self.assertEqual(third.name, "session_session2.hdf5")

    def test_frame_directory_matches_recording_stem(self):
        csv_path = Path("recordings/bare_hand_teleop_20260820_120000.csv")

        self.assertEqual(
            bare.frame_recording_directory(csv_path),
            Path("recordings/bare_hand_teleop_20260820_120000_frames"),
        )

    def test_accepts_full_and_short_choices(self):
        self.assertEqual(bare.prompt_recording_decision(lambda _prompt: "S"), "save")
        self.assertEqual(
            bare.prompt_recording_decision(lambda _prompt: "discard"), "discard"
        )

    def test_reprompts_after_invalid_choice(self):
        choices = iter(["invalid", "d"])
        self.assertEqual(
            bare.prompt_recording_decision(lambda _prompt: next(choices)),
            "discard",
        )

    def test_discard_removes_csv_and_frame_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "recording.csv"
            frame_directory = Path(temp_dir) / "recording_frames"
            csv_path.touch()
            frame_directory.mkdir()
            (frame_directory / "frame_000001.jpg").touch()

            bare.discard_recording([csv_path, frame_directory])

            self.assertFalse(csv_path.exists())
            self.assertFalse(frame_directory.exists())

    def test_reset_allows_a_later_loss_cycle(self):
        hands = bare.QuestHandSubsystem(
            bare.parse_args([]),
            ["left", "right"],
            threading.Event(),
            recording_loss_event=threading.Event(),
        )
        hands.all_hands_were_active = True
        hands.recording_loss_reported = True
        hands.reset_recording_loss_cycle()

        self.assertFalse(hands.all_hands_were_active)
        self.assertFalse(hands.recording_loss_reported)


class ArgumentTests(unittest.TestCase):
    def test_recorded_image_size_defaults_and_overrides(self):
        defaults = bare.parse_args([])
        self.assertEqual(defaults.record_image_scale, 0.5)
        self.assertEqual(defaults.record_image_quality, 80)

        custom = bare.parse_args(
            ["--record-image-scale", "0.35", "--record-image-quality", "70"]
        )
        self.assertEqual(custom.record_image_scale, 0.35)
        self.assertEqual(custom.record_image_quality, 70)

    def test_side_and_default_safety_action(self):
        args = bare.parse_args(["--left"])
        self.assertEqual(bare.selected_sides(args), ["left"])
        self.assertTrue(args.open_on_tracking_loss)

    def test_hold_on_tracking_loss(self):
        args = bare.parse_args(["--hold-on-tracking-loss"])
        self.assertFalse(args.open_on_tracking_loss)

    def test_tactile_angle_protection_arguments(self):
        args = bare.parse_args([])
        self.assertTrue(args.tactile_angle_protect)
        self.assertEqual(args.tactile_angle_threshold, (0.3,) * 5)
        self.assertTrue(args.native_force_control)
        self.assertEqual(
            args.left_native_force_threshold,
            connect2.LEFT_FORCE_CONTROL_THRESHOLDS,
        )
        self.assertEqual(
            args.right_native_force_threshold,
            connect2.RIGHT_FORCE_CONTROL_THRESHOLDS,
        )

        args = bare.parse_args(
            [
                "--no-tactile-angle-protect",
                "--tactile-angle-threshold",
                "1",
                "2",
                "3",
                "4",
                "5",
            ]
        )
        self.assertFalse(args.tactile_angle_protect)
        self.assertEqual(args.tactile_angle_threshold, [1.0, 2.0, 3.0, 4.0, 5.0])


class InitialArmPoseTests(unittest.TestCase):
    def test_saved_pose_round_trips_into_teleop_loader(self):
        import json

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "initial_arm_joints.json"
            path.write_text(
                json.dumps(
                    {
                        "left": [1, 2, 3, 4, 5, 6, 7],
                        "right": [8, 9, 10, 11, 12, 13, 14],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                bare.load_initial_arm_joints(path),
                {
                    "left": (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
                    "right": (8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0),
                },
            )

    def test_move_uses_loaded_pose(self):
        class FakeArm:
            name = "LEFT"
            joint_count = 7
            ip = "test"

        class FakeApi:
            class mode_e:
                T_MODE_POSITION = "position"
                T_MODE_CART_IMPEDANCE = "cart_impedance"

            def __init__(self, target):
                self.target = list(target)
                self.commanded = None
                self.modes = []

            def changeControlMode(self, mode, ipAddress):
                self.modes.append((mode, ipAddress))
                return True

            def stop(self, _ipAddress):
                return True

            def leaveForceMode(self, _mode, ipAddress):
                return False

            def moveJToTarget(self, target, _velocity, _acceleration, ipAddress):
                self.commanded = (list(target), ipAddress)
                return True

            def getRobotState(self, _ip):
                return 2

            def getJointPos(self, values, ipAddress):
                values[:] = self.target
                return True

        target = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
        api = FakeApi(target)
        bare.move_arms_to_initial_position(
            {"left": FakeArm()}, api, initial_joints={"left": target}
        )
        self.assertEqual(api.commanded, (list(target), "test"))
        self.assertEqual(
            api.modes,
            [("position", "test"), ("cart_impedance", "test")],
        )


class TactileAngleProtectionTests(unittest.TestCase):
    class FakeTactileModule:
        def __init__(self, values, valid=True):
            self.values = values
            self.valid = valid

        def get_shared_data(self):
            return list(self.values)

        def has_tactile_data(self, is_right):
            return self.valid

    def make_hands(self, values, enabled=True, valid=True):
        args = bare.parse_args([] if enabled else ["--no-tactile-angle-protect"])
        hands = bare.QuestHandSubsystem(
            args, ["left"], threading.Event()
        )
        hands.module = self.FakeTactileModule(values, valid)
        return hands

    def test_loaded_fingers_stop_closing_independently(self):
        hands = self.make_hands([0.6, 0.1, 0.7, 0.1, 0.8] + [0.0] * 5)
        hands.last_robot_command["left"] = [90, 10, 20, 30, 40, 50]

        protected = hands.apply_tactile_angle_protection(
            "left", [90, 15, 25, 35, 45, 55]
        )

        self.assertEqual(protected, [90, 10, 22, 30, 42, 50])

    def test_unloaded_closing_is_limited_to_one_step(self):
        hands = self.make_hands([0.0] * 10)
        hands.last_robot_command["left"] = [90, 10, 20, 30, 40, 50]

        protected = hands.apply_tactile_angle_protection(
            "left", [90, 30, 40, 50, 60, 70]
        )

        self.assertEqual(protected, [90, 12, 22, 32, 42, 52])

    def test_loaded_finger_can_open(self):
        hands = self.make_hands([10.0] * 5 + [0.0] * 5)
        hands.last_robot_command["left"] = [90, 50, 50, 50, 50, 50]

        protected = hands.apply_tactile_angle_protection(
            "left", [90, 20, 20, 20, 20, 20]
        )

        self.assertEqual(protected, [90, 20, 20, 20, 20, 20])

    def test_missing_data_holds_closing_but_disabled_protection_passes(self):
        command = [90, 10, 20, 30, 40, 50]
        hands = self.make_hands([10.0] * 10, valid=False)
        self.assertEqual(
            hands.apply_tactile_angle_protection("left", command),
            [90, 0, 0, 0, 0, 0],
        )

        hands = self.make_hands([10.0] * 10, enabled=False)
        self.assertEqual(
            hands.apply_tactile_angle_protection("left", command), command
        )

    def test_right_hand_uses_right_tactile_slice(self):
        args = bare.parse_args([])
        hands = bare.QuestHandSubsystem(args, ["right"], threading.Event())
        hands.module = self.FakeTactileModule([0.0] * 5 + [10.0] * 5)
        hands.last_robot_command["right"] = [90, 1, 2, 3, 4, 5]

        protected = hands.apply_tactile_angle_protection(
            "right", [90, 11, 12, 13, 14, 15]
        )

        self.assertEqual(protected, [90, 1, 2, 3, 4, 5])


class NativeForceIntegrationTests(unittest.TestCase):
    class FakeController:
        def __init__(self, succeeds=True):
            self.succeeds = succeeds
            self.calls = []

        def send_angles(self, command):
            self.calls.append(("angles", list(command)))

        def configure_force_control(self, **parameters):
            self.calls.append(("configure", parameters))
            return self.succeeds

        def start_force_control(self):
            self.calls.append(("start",))
            return self.succeeds

        def stop_force_control(self):
            self.calls.append(("stop",))
            return self.succeeds

    def make_hands(self):
        args = bare.parse_args([])
        return bare.QuestHandSubsystem(args, ["left"], threading.Event())

    def test_initialization_uses_selected_sides_force_initial_angles(self):
        args = bare.parse_args([])
        hands = bare.QuestHandSubsystem(args, ["left", "right"], threading.Event())
        left = self.FakeController()
        right = self.FakeController()

        hands._initialize_force_position("left", left)
        hands._initialize_force_position("right", right)

        self.assertEqual(
            left.calls,
            [("angles", list(connect2.LEFT_FORCE_CONTROL_INITIAL_ANGLES))],
        )
        self.assertEqual(
            right.calls,
            [("angles", list(connect2.RIGHT_FORCE_CONTROL_INITIAL_ANGLES))],
        )
        self.assertEqual(
            hands.last_robot_command["left"],
            list(connect2.LEFT_FORCE_CONTROL_INITIAL_ANGLES),
        )

    def test_every_quest_session_starts_at_initial_gesture(self):
        hands = self.make_hands()
        controller = self.FakeController()
        quest_open = [0.0] * 6
        hold = connect2.LEFT_FORCE_CONTROL_QUEST_START_HOLD_SECONDS

        hands._handle_quest_angles("left", controller, quest_open, now=10.0)
        self.assertEqual(
            controller.calls,
            [("angles", list(connect2.LEFT_FORCE_CONTROL_INITIAL_ANGLES))],
        )

        hands._handle_quest_angles(
            "left", controller, quest_open, now=10.0 + hold / 2.0
        )
        self.assertEqual(len(controller.calls), 1)

        hands._handle_quest_angles(
            "left", controller, quest_open, now=10.0 + hold
        )
        self.assertEqual(len(controller.calls), 1)
        self.assertEqual(
            hands.last_robot_command["left"],
            list(connect2.LEFT_FORCE_CONTROL_INITIAL_ANGLES),
        )

        hands.command_active["left"] = False
        hands.quest_command_ready_time["left"] = None
        hands._handle_quest_angles("left", controller, quest_open, now=20.0)
        self.assertEqual(
            controller.calls[-1],
            ("angles", list(connect2.LEFT_FORCE_CONTROL_INITIAL_ANGLES)),
        )

    def test_closing_starts_one_firmware_managed_grasp(self):
        hands = self.make_hands()
        controller = self.FakeController()

        hands._send_command("left", controller, [90, 35, 35, 35, 35, 35])
        hands._send_command("left", controller, [90, 50, 50, 50, 50, 50])

        self.assertTrue(hands.native_force_active["left"])
        self.assertEqual([call[0] for call in controller.calls], ["configure", "start"])
        parameters = controller.calls[0][1]
        self.assertEqual(parameters["initial_angles"], [90, 35, 35, 35, 35, 35])
        self.assertEqual(
            parameters["maximum_angles"],
            connect2.LEFT_FORCE_CONTROL_MAXIMUM_ANGLES,
        )
        self.assertEqual(
            parameters["thresholds"], connect2.LEFT_FORCE_CONTROL_THRESHOLDS
        )
        self.assertEqual(parameters["speed"], connect2.LEFT_FORCE_CONTROL_SPEEDS)
        self.assertEqual(parameters["enables"], connect2.LEFT_FORCE_CONTROL_ENABLES)

    def test_right_hand_uses_right_force_parameters(self):
        args = bare.parse_args(
            [
                "--right-native-force-threshold",
                "101",
                "102",
                "103",
                "104",
                "105",
                "--right-native-force-speed",
                "121",
                "122",
                "123",
                "124",
                "125",
                "126",
                "--right-native-force-trigger-angle",
                "40",
            ]
        )
        hands = bare.QuestHandSubsystem(args, ["right"], threading.Event())
        controller = self.FakeController()

        hands._send_command("right", controller, [90, 35, 35, 35, 35, 35])
        self.assertEqual(controller.calls, [])

        hands._send_command("right", controller, [90, 45, 45, 45, 45, 45])
        parameters = controller.calls[0][1]
        self.assertEqual(parameters["thresholds"], [101, 102, 103, 104, 105])
        self.assertEqual(parameters["speed"], [121, 122, 123, 124, 125, 126])

    def test_open_gesture_exits_force_mode_then_resumes_angles(self):
        hands = self.make_hands()
        controller = self.FakeController()
        hands.native_force_active["left"] = True

        command = [90, 10, 10, 10, 10, 10]
        hands._send_command("left", controller, command)

        self.assertFalse(hands.native_force_active["left"])
        self.assertEqual(
            controller.calls,
            [
                ("stop",),
                ("angles", list(connect2.LEFT_FORCE_CONTROL_INITIAL_ANGLES)),
            ],
        )

    def test_legacy_mode_keeps_continuous_angle_commands(self):
        args = bare.parse_args(
            ["--no-native-force-control", "--no-tactile-angle-protect"]
        )
        hands = bare.QuestHandSubsystem(args, ["left"], threading.Event())
        controller = self.FakeController()
        command = [90, 60, 60, 60, 60, 60]

        hands._send_command("left", controller, command)

        self.assertEqual(controller.calls, [("angles", command)])

    def test_failed_forced_release_preserves_active_state_for_retry(self):
        hands = self.make_hands()
        controller = self.FakeController(succeeds=False)
        hands.native_force_active["left"] = True

        self.assertFalse(hands._open_hand("left", controller))

        self.assertTrue(hands.native_force_active["left"])
        self.assertEqual(controller.calls, [("stop",)])

    def test_tracking_cancel_returns_to_initial_pose(self):
        hands = self.make_hands()
        controller = self.FakeController()
        hands.native_force_active["left"] = True

        self.assertTrue(hands._open_hand("left", controller))

        self.assertEqual(
            controller.calls,
            [
                ("stop",),
                ("angles", list(connect2.LEFT_FORCE_CONTROL_INITIAL_ANGLES)),
            ],
        )


class RecordingTests(unittest.TestCase):
    def setUp(self):
        connect2.reset_tactile_data()

    def test_raw_taxels_are_retained_in_hardware_order(self):
        raw = list(range(80))
        connect2.update_hand_data(False, [1.0] * 5, raw)

        self.assertTrue(connect2.has_tactile_data(False))
        self.assertFalse(connect2.has_tactile_data(True))
        self.assertEqual(connect2.get_shared_taxels(False), raw)

    def test_camera_images_wait_for_csv_frame_token(self):
        started = threading.Event()
        synchronizer = bare.RecordingFrameSynchronizer()
        with tempfile.TemporaryDirectory() as temp_dir:
            frame_directory = Path(temp_dir) / "recording_frames"
            camera = bare.Zed720CameraStreamer(
                5000,
                threading.Event(),
                frame_directory=frame_directory,
                frame_start_event=started,
                frame_synchronizer=synchronizer,
            )
            camera.cv2 = CameraConfigurationTests.FakeCv2()
            camera._start_frame_workers()
            frame = CameraConfigurationTests.FakeFrame()
            try:
                camera._write_video_frame(frame)
                self.assertEqual(camera.frames_queued, 0)

                started.set()
                synchronizer.request_frame()
                camera._write_video_frame(frame)
                camera._write_video_frame(frame)
                path, was_created = camera.finish_recording()
                self.assertTrue(was_created)
                self.assertEqual(path, frame_directory)
                self.assertEqual(camera.frames_written, 1)
                self.assertEqual(
                    camera.cv2.paths, [frame_directory / "frame_000001.jpg"]
                )
            finally:
                camera.stop()

    def test_bare_hand_csv_has_raw_taxels_and_no_command_pose(self):
        class FakeHands:
            def has_valid_angles(self, side):
                return True

            def has_valid_tactile(self, side):
                return True

            def snapshot(self, side):
                return list(range(6)), [1.0] * 5

            def raw_tactile_snapshot(self, side):
                return list(range(80))

        class FakeArm:
            initialized_offset = True
            fault_latched = False
            last_packet_ts = float("inf")
            joint_count = 7
            ip = "fake"

        class FakeApi:
            @staticmethod
            def getJointPos(values, ipAddress):
                values[:] = range(7)
                return True

            @staticmethod
            def getTcpPos(values, ipAddress):
                values[:] = range(6)
                return True

        class FakeForceTorque:
            COLUMNS = (
                "force_fx_n",
                "force_fy_n",
                "force_fz_n",
                "torque_mx_nm",
                "torque_my_nm",
                "torque_mz_nm",
            )

            def snapshot(self, now):
                return [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "recording.csv"
            recording_started = threading.Event()
            recorder = base.CsvRecorder(
                path,
                20.0,
                FakeHands(),
                {"left": FakeArm()},
                FakeApi,
                include_raw_taxels=True,
                include_command_pose=False,
                auxiliary_sensor=FakeForceTorque(),
                recording_started_event=recording_started,
            )
            self.assertFalse(recording_started.is_set())
            self.assertTrue(recorder.sample_if_due(recorder.next_sample))
            self.assertTrue(recording_started.is_set())
            recorder.close()

            with path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.reader(csv_file))

        header = rows[0]
        self.assertEqual(len(base.CsvRecorder.TAXEL_COLUMNS), 80)
        self.assertEqual(len(header), 113)
        self.assertIn("tactile_thumb_taxel_01_raw", header)
        self.assertIn("tactile_pinky_taxel_16_raw", header)
        self.assertEqual(
            header[94:100],
            [
                "force_fx_n",
                "force_fy_n",
                "force_fz_n",
                "torque_mx_nm",
                "torque_my_nm",
                "torque_mz_nm",
            ],
        )
        self.assertNotIn("arm_cmd_x_m", header)
        self.assertEqual(len(rows[1]), len(header))

    def test_act_csv_combines_both_hands_and_records_actions_once(self):
        class FakeHands:
            def has_valid_angles(self, side):
                return True

            def has_valid_tactile(self, side):
                return True

            def snapshot(self, side):
                offset = 0 if side == "left" else 10
                return list(range(offset, offset + 6)), [1.0] * 5

            def command_snapshot(self, side):
                return [90.0, 2.0, 3.0, 4.0, 5.0, 6.0]

            def raw_tactile_snapshot(self, side):
                return list(range(80))

        class FakeArm:
            initialized_offset = True
            fault_latched = False
            last_packet_ts = float("inf")
            joint_count = 7
            ip = "fake"
            cmd_pose = [10.0] * 6

        class FakeApi:
            @staticmethod
            def getJointPos(values, ipAddress):
                values[:] = range(7)
                return True

            @staticmethod
            def getTcpPos(values, ipAddress):
                values[:] = range(6)
                return True

        class FakeForceTorque:
            COLUMNS = ("force_fx_n", "force_fy_n", "force_fz_n")

            def snapshot(self, now):
                return [1.0, 2.0, 3.0]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "act.csv"
            recorder = base.CsvRecorder(
                path,
                20.0,
                FakeHands(),
                {"left": FakeArm(), "right": FakeArm()},
                FakeApi,
                include_raw_taxels=True,
                include_command_pose=True,
                auxiliary_sensor=FakeForceTorque(),
                include_hand_commands=True,
                act_mode=True,
            )
            self.assertTrue(recorder.sample_if_due(recorder.next_sample))
            recorder.close()

            with path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.reader(csv_file))

        self.assertEqual(len(rows), 2)
        header, values = rows
        self.assertIn("left_hand_measured_thumb_rotate_deg", header)
        self.assertIn("right_hand_command_pinky_bend_deg", header)
        self.assertIn("left_arm_joint_1_rad", header)
        self.assertIn("left_arm_joint_7_rad", header)
        self.assertIn("right_arm_joint_1_rad", header)
        self.assertIn("right_arm_joint_7_rad", header)
        self.assertEqual(header.count("force_fx_n"), 1)
        self.assertNotIn("side", header)
        self.assertEqual(len(values), len(header))


if __name__ == "__main__":
    unittest.main()
