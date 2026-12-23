"""Offline adapter tests with the workstation's grasp configuration."""
import os
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from act_inference_server import ACTBackend, ObservationPacket, training_image


class TestACTBackend(unittest.TestCase):
    def setUp(self):
        repo = Path(os.getenv("DEXMAN_LEROBOT_ROOT", Path.home() / "Dexman_Lerobot"))
        self.policy = Mock(chunk_size=2, use_force_model=False)
        self.backend = ACTBackend(self.policy, repo, 1)
        hands = self.backend.mapping.sides
        state = np.r_[np.arange(14), hands["left"].open_active_rad,
                      hands["right"].open_active_rad + hands["right"].delta_active_rad]
        self.obs = ObservationPacket(session_id="test", seq=2, timestamp_ns=1,
                                     state=state.astype(np.float32),
                                     images={"scene": np.zeros((480, 640, 3), np.uint8)})

    def test_client_and_policy_order(self):
        self.policy.predict_chunk.return_value = np.arange(32).reshape(2, 16)
        result = self.backend.predict(self.obs)
        data = self.policy.predict_chunk.call_args.args[0]
        np.testing.assert_allclose(data["qpos"], [7,8,9,10,11,12,13,1,0,1,2,3,4,5,6,0], atol=1e-6)
        self.assertNotIn("contact_force", data)
        np.testing.assert_array_equal(result.actions[1], [24,25,26,27,28,29,30,16,17,18,19,20,21,22,31,23])
        self.assertEqual((result.session_id, result.seq), ("test", 2))
        self.backend.reset()
        self.policy.reset.assert_called_once()

    def test_compensated_force(self):
        self.policy.use_force_model = True
        repo = Path(os.getenv("DEXMAN_LEROBOT_ROOT", Path.home() / "Dexman_Lerobot"))
        backend = ACTBackend(self.policy, repo, 1)
        self.assertEqual(backend.spec.profile["include_wrench"], "none")
        self.assertEqual(backend.spec.extra["wrench_compensated_dim"], 12)
        for invalid in (None, np.zeros(6), np.full(12, np.nan)):
            with self.assertRaises(ValueError):
                backend.observation(ObservationPacket(session_id="s", seq=0, timestamp_ns=1,
                                    images=self.obs.images, state=self.obs.state, wrench=np.ones(12), wrench_compensated=invalid))
        values = np.arange(12, dtype=np.float32)
        packet = ObservationPacket(session_id="s", seq=0, timestamp_ns=1, images=self.obs.images,
                                   state=self.obs.state, wrench=np.ones(12), wrench_compensated=values)
        np.testing.assert_array_equal(backend.observation(packet)["contact_force"], values)

    def test_scene_letterbox(self):
        rgb = np.full((720, 1280, 3), (10, 20, 30), np.uint8)
        result = training_image(rgb)
        self.assertEqual(result.shape, (480, 640, 3))
        self.assertFalse(result[:60].any() or result[-60:].any())
        self.assertTrue((result[60:-60] == [10, 20, 30]).all())
