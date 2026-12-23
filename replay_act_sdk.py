"""Send one recorded ACT observation to the SDK and check the predicted start pose."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import uuid

import h5py
import numpy as np

from dexman_inference_sdk import InferenceClient
from lerobot_policy_dexman.grasp import HandGraspMapping
from lerobot_policy_dexman.schema import ConversionProfile
from lerobot_teleoperator_quest.motion.policy_guard import PolicyActionGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--url", default="http://127.0.0.1:" + os.getenv("ACT_SERVER_PORT", "8780"))
    args = parser.parse_args()
    sides = ("left", "right")
    client = InferenceClient(args.url, timeout_s=5, image_encoding="raw")
    try:
        spec = client.connect()
        profile = ConversionProfile.from_dict(spec.profile)
        repo = Path(os.environ["DEXMAN_LEROBOT_ROOT"])
        guard = PolicyActionGuard(profile, HandGraspMapping.load(repo / "configs/controller_hand_grasp.yaml"))
        guard.validate_spec(spec, active_arms=sides, active_hands=sides)
        session = uuid.uuid4().hex
        client.reset(session)
        i = args.frame
        with h5py.File(args.episode, "r") as f:
            q = f["observations/qpos"][i]
            arms = np.r_[q[8:15], q[:7]]
            hands = {s: f[f"raw/observation.raw.{s}_hand.actual_logical_rad"][i] for s in sides}
            packet = guard.build_observation(
                session_id=session, seq=0, q_arm_14=arms, q_hand_logical=hands,
                images={"scene": f["observations/images/color"][i]},
            )
            if spec.extra.get("wrench_compensated_dim") == 12:
                packet = replace(packet, wrench_compensated=f["observations/contact_force"][i])
        chunk = client.predict(packet)
        if chunk.actions.shape != (spec.chunk_size, spec.action_dim) or not np.isfinite(chunk.actions).all():
            raise ValueError("Invalid ACT action chunk")
        target, _, _ = guard.decode_target(chunk.actions[0], q_arm_meas_14=arms, q_hand_logical=hands)
        ok, delta, reason = guard.check_startup_alignment(target, arms)
        print(f"frame={i} actions={chunk.actions.shape} infer_ms={chunk.infer_ms:.2f} max_delta_deg={delta:.2f}")
        if not ok:
            raise SystemExit(reason)
    finally:
        client.close()


if __name__ == "__main__":
    main()
