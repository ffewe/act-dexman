"""Offline hand and arm homing tests. No robot SDK or device is used."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

if __package__:
    from . import act_home
else:
    import act_home


class HandHomeTest(unittest.TestCase):
    def setUp(self):
        self.now = 1.0
        self.right = np.full(13, 0.2)
        self.sent = []
        self.delay = 0.24
        self.arms = {s: MagicMock(joints=np.zeros(7), velocities=np.zeros(7))
                     for s in act_home.SIDES}
        for arm in self.arms.values():
            arm.api.isCollision.return_value = False
        self.clients = {s: MagicMock() for s in act_home.SIDES}
        for client in self.clients.values():
            client.command.return_value = {"sdk_applied": True}
        self.clients["right"].command.side_effect = self.send
        self.hands = SimpleNamespace(clients=self.clients, feedback=self.feedback,
                                     active_indices=np.arange(13), active_names=list(range(13)))

    def send(self, q, *, require_immediate):
        self.assertTrue(require_immediate)
        self.sent.append((self.now, q.copy()))
        return {"sdk_applied": True}

    def feedback(self):
        for stamp, q in self.sent:
            if stamp + self.delay <= self.now:
                self.right = q
        result = {}
        for side in act_home.SIDES:
            active = self.right if side == "right" else np.zeros(13)
            result[side] = dict(active_rad=active, home_active_rad=np.zeros(13),
                                logical_rad=np.pad(active, (0, 3)), hand_open=active[0],
                                sample_ns=int(self.now * 1e9))
        return result

    def run_home(self):
        stop = MagicMock()
        stop.is_set.return_value = False
        stop.wait.side_effect = lambda dt: setattr(self, "now", self.now + dt)
        args = SimpleNamespace(no_control=False, workspace_clear=True)
        with patch.object(act_home, "time") as clock:
            clock.monotonic.side_effect = lambda: self.now
            clock.monotonic_ns.side_effect = lambda: int(self.now * 1e9)
            act_home.restore_hands(self.arms, self.hands, lambda *a, hand_goal: hand_goal,
                                   args, stop, deadline=10.0)

    def test_delayed_feedback(self):
        self.run_home()
        for client in self.clients.values():
            client.command.assert_called_once()
            np.testing.assert_array_equal(client.command.call_args.args[0], np.zeros(13))
        self.assertEqual(len(self.sent), 1)
        self.assertLessEqual(np.max(abs(self.right)), 0.05)
        self.assertGreaterEqual(self.now - self.sent[-1][0], 0.089)
        self.assertGreater(self.clients["right"].heartbeat.call_count, 3)

    def test_stalled_hand(self):
        self.delay = 100
        with self.assertRaisesRegex(RuntimeError, "stalled.*right"):
            self.run_home()
        self.assertEqual(len(self.sent), 1)
        for arm in self.arms.values():
            arm.command.assert_not_called()

    def test_abrupt_tracking_error(self):
        self.delay = 100
        original = self.feedback

        def feedback():
            if self.sent:
                self.right[2] += 0.15
            return original()

        self.hands.feedback = feedback
        with self.assertRaisesRegex(RuntimeError, "tracking limit exceeded: right 2"):
            self.run_home()
        self.assertEqual(len(self.sent), 1)

    def test_repeated_feedback(self):
        original = self.feedback

        def feedback():
            sample = original()
            sample["right"]["sample_ns"] = 1_000_000_000
            return sample

        self.hands.feedback = feedback
        with self.assertRaisesRegex(RuntimeError, "right stale joint feedback"):
            self.run_home()
        self.assertFalse(self.sent)

    def test_already_open_does_not_command(self):
        self.right[:] = 0
        self.run_home()
        for client in self.clients.values():
            client.command.assert_not_called()

    def test_settle_before_command(self):
        original = self.feedback
        def feedback():
            if self.now < 1.10:
                self.right[2] = 0.0
            elif not self.sent:
                self.right[2] = 0.1186
            return original()
        self.hands.feedback = feedback
        self.run_home()
        self.assertGreaterEqual(self.sent[0][0], 1.22)
        self.assertEqual(len(self.sent), 1)

    def test_thumb_moves_away_after_command(self):
        self.hands.active_names[10] = "thumb_joint2"
        original = self.feedback
        def feedback():
            if self.sent:
                self.right[10] += 0.1186
            return original()
        self.hands.feedback = feedback
        with self.assertRaisesRegex(RuntimeError, "right thumb_joint2 .*increase=0.1186 rad.*history"):
            self.run_home()
        self.assertEqual(len(self.sent), 1)
        for arm in self.arms.values():
            arm.command.assert_not_called()

    def test_missing_receipt(self):
        self.clients["left"].command.return_value = {"sdk_applied": False}
        with self.assertRaisesRegex(RuntimeError, "not applied"):
            self.run_home()
        self.assertFalse(self.sent)


class MoveJHomeTest(unittest.TestCase):
    def setUp(self):
        self.targets = {s: np.full(7, x) for s, x in zip(act_home.SIDES, (0.2, -0.3))}
        self.api = MagicMock()
        self.api.isCollision.return_value = False
        self.api.getRobotState.return_value = 2
        self.arms = {s: MagicMock(api=self.api, ip=s, joints=np.zeros(7), velocities=np.zeros(7),
                                  lower=-np.ones(7), upper=np.ones(7)) for s in act_home.SIDES}
        self.hands = MagicMock()
        self.hands.feedback.return_value = {
            s: dict(active_rad=np.zeros(13), home_active_rad=np.zeros(13),
                    hand_open=0, logical_rad=np.zeros(16)) for s in act_home.SIDES}
        self.check = MagicMock(return_value=True)
        self.stop = MagicMock()
        self.stop.is_set.return_value = False

    def home(self):
        args = SimpleNamespace(no_control=False, workspace_clear=True, home_timeout=30)
        with patch.object(act_home, "restore_hands"):
            act_home.return_home(self.arms, self.hands, self.targets, self.check,
                                 args, self.stop, 0.4, 0.4)

    def test_sequential_ip_and_parameters(self):
        def move(q, v, a, ipAddress):
            self.assertEqual((v, a), (0.4, 0.4))
            np.testing.assert_array_equal(q, self.targets[ipAddress])
            self.arms[ipAddress].joints = np.asarray(q)
            return True
        self.api.moveJToTarget.side_effect = move
        self.home()
        calls = self.api.moveJToTarget.call_args_list
        self.assertEqual([c.kwargs["ipAddress"] for c in calls], ["left", "right"])
        self.api.servoJ.assert_not_called()

    def test_rejected(self):
        self.api.moveJToTarget.return_value = False
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.home()
        self.assertEqual(self.api.moveJToTarget.call_count, 1)
        self.assertEqual(self.api.stop.call_count, 2)

    def test_blocked(self):
        self.check.return_value = False
        with self.assertRaisesRegex(RuntimeError, "path rejected"):
            self.home()
        self.api.moveJToTarget.assert_not_called()
        self.assertEqual(self.api.stop.call_count, 2)

    def test_interrupt(self):
        self.stop.is_set.side_effect = [False, False, True]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.home()
        self.assertEqual(self.api.moveJToTarget.call_count, 1)
        self.assertEqual(self.api.stop.call_count, 2)

    def test_already_home(self):
        for side, arm in self.arms.items():
            arm.joints = self.targets[side]
        self.home()
        self.api.moveJToTarget.assert_not_called()


if __name__ == "__main__":
    unittest.main()
