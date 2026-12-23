"""Hardware-independent Dexman InferenceSDK backend for bimanual ACT."""
import argparse
import os
from pathlib import Path
import time

import cv2
import numpy as np

from dexman_inference_sdk import (
    PROTOCOL_VERSION, ActionChunk, InferenceServer, ObservationPacket, PolicyBackend, ServerSpec,
)
from lerobot_policy_dexman.grasp import HandGraspMapping
from lerobot_policy_dexman.schema import ConversionProfile

from act_real_act_policy_16d import load_policy

# ACT: right arm, right closure, left arm, left closure.
# Client: left arm, right arm, left closure, right closure.
ACTION_TO_CLIENT = [*range(8, 15), *range(7), 15, 7]
SCENE = (720, 1280, 3)


def training_image(rgb):
    """Same full-frame RGB letterbox as convert_lerobot_v3_to_act_hdf5.py."""
    h, w = rgb.shape[:2]
    if min(h, w) < 1:
        raise ValueError("Empty scene image")
    scale = min(640 / w, 480 / h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (640 - width) // 2, (480 - height) // 2
    result = np.zeros((480, 640, 3), np.uint8)
    result[top:top + height, left:left + width] = cv2.resize(
        rgb, (width, height), interpolation=cv2.INTER_AREA)
    return result


class ACTBackend(PolicyBackend):
    def __init__(self, policy, repo, n_action_steps):
        self.policy = policy
        if not 1 <= n_action_steps <= policy.chunk_size:
            raise ValueError("Expected 1 <= n_action_steps <= ACT_CHUNK_SIZE")
        variant = "ft" if policy.use_force_model else "visual"
        # Request measured active angles to reproduce training's per-joint
        # clipped mean. Client gripper1 observations use a different projection.
        profile = ConversionProfile(
            name=f"act_peg_in_hole_{variant}", cameras=("scene",), fps=30,
            hand_joint_representation="active13", hand_action_representation="gripper1",
            hand_grasp_config="configs/controller_hand_grasp.yaml",
            include_wrench="none",
            state_layout="separate", action_mode="absolute",
        )
        profile.validate()
        self.mapping = HandGraspMapping.load(repo / profile.hand_grasp_config)
        self.mapping.validate_sides(profile.hand_sides)
        self.spec = ServerSpec(
            protocol_version=PROTOCOL_VERSION, model_type="act", profile=profile.to_dict(),
            chunk_size=policy.chunk_size, n_action_steps=n_action_steps, fps=profile.fps,
            default_task="Insert the peg into the hole", cameras={"scene": SCENE},
            state_dim=len(profile.state_feature_names()), action_dim=len(profile.action_feature_names()),
            action_mode=profile.action_mode, hand_action_representation=profile.hand_action_representation,
            extra={"variant": variant, "hand_grasp_sha256": self.mapping.sha256,
                   "wrench_dim": 0, "wrench_compensated_dim": 12 if policy.use_force_model else 0},
        )

    def health_info(self):
        return {"device": str(self.policy.device), "ready": True}

    def get_spec(self):
        return self.spec

    def reset(self, task=None):
        self.policy.reset()

    def _closure(self, side, angles):
        profile = self.mapping.sides[side]
        delta = profile.delta_active_rad
        moving = delta != 0
        values = (angles - profile.open_active_rad)[moving] / delta[moving]
        return np.clip(values, 0, 1).mean()

    def observation(self, obs):
        state = obs.state
        if state is None or state.shape != (self.spec.state_dim,) or not np.isfinite(state).all():
            raise ValueError("Expected 40 finite state values: left7 right7 left13 right13")
        if "scene" not in obs.images:
            raise ValueError("Missing RGB image: scene")
        qpos = np.empty(16, np.float32)
        qpos[:7], qpos[8:15] = state[7:14], state[:7]
        qpos[7] = self._closure("right", state[27:40])
        qpos[15] = self._closure("left", state[14:27])
        data = {"qpos": qpos, "images": {"color": training_image(obs.images["scene"])}}
        if self.policy.use_force_model:
            comp = obs.wrench_compensated
            if comp is None or comp.shape != (12,) or not np.isfinite(comp).all():
                raise ValueError("ft requires wrench_compensated (left6, right6)")
            data["contact_force"] = comp
        return data

    def predict(self, obs: ObservationPacket) -> ActionChunk:
        start = time.perf_counter()
        chunk = self.policy.predict_chunk(self.observation(obs))
        actions = np.ascontiguousarray(chunk[:, ACTION_TO_CLIENT], dtype=np.float32)
        return ActionChunk(session_id=obs.session_id, seq=obs.seq, actions=actions,
                           action_mode=self.spec.action_mode, server_timestamp_ns=time.monotonic_ns(),
                           infer_ms=(time.perf_counter() - start) * 1000)

    def warmup(self):
        sample = ObservationPacket(session_id="warmup", seq=0, timestamp_ns=time.monotonic_ns(),
                                   state=np.zeros(self.spec.state_dim, np.float32),
                                   images={"scene": np.zeros(SCENE, np.uint8)},
                                   wrench_compensated=np.zeros(12, np.float32) if self.policy.use_force_model else None)
        print("Warm-up (ms)", [round(self.predict(sample).infer_ms, 1) for _ in range(3)])
        self.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("ACT_SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.getenv("ACT_SERVER_PORT", "8780"))
    parser.add_argument("--model-type", choices=("auto", "visual", "ft"))
    parser.add_argument("--ckpt-dir")
    parser.add_argument("--ckpt-name")
    parser.add_argument("--device")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--n-action-steps", "--query-frequency", type=int,
                        default=os.getenv("ACT_QUERY_FREQUENCY", "40"))
    parser.add_argument("--check", action="store_true", help="warm up and print spec without listening")
    args = parser.parse_args()
    for name in ("ckpt_dir", "ckpt_name", "device", "chunk_size"):
        value = getattr(args, name)
        if value is not None:
            os.environ["ACT_" + name.upper()] = str(value)
    # In SDK mode the client buffers chunks. Never reuse a previous request.
    os.environ.update(ACT_QUERY_FREQUENCY=str(args.n_action_steps), ACT_TEMPORAL_AGG="False")
    repo = Path(os.environ.get("DEXMAN_LEROBOT_ROOT", Path.home() / "Dexman_Lerobot"))
    backend = ACTBackend(load_policy(model_type=args.model_type), repo, args.n_action_steps)
    backend.warmup()
    spec = backend.get_spec()
    if args.check:
        print(spec.to_dict())
        return
    print(f"ACT {spec.extra['variant']} on {backend.policy.device}, checkpoint={backend.policy.ckpt_path}, "
          f"chunk={spec.chunk_size}, n_action_steps={spec.n_action_steps}, fps={spec.fps}")
    InferenceServer(backend, host=args.host, port=args.port).run()


if __name__ == "__main__":
    main()
