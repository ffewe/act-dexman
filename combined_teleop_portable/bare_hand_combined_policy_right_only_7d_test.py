"""Test deploy for the 7D right-arm ACT policy.

Same hardware path as bare_hand_combined_policy_right_only_7d.py, with three
control-loop changes:

* each ACT forward pass is timed and printed when it finishes
* each executed chunk step prints its index, then the index sent to servoJ
* after ACT_QUERY_FREQUENCY actions, the next inference waits for "continue"

Observation qpos is not printed.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path
from typing import Any

_BASE_PATH = Path(__file__).resolve().with_name(
    "bare_hand_combined_policy_right_only_7d.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "bare_hand_combined_policy_right_only_7d",
    _BASE_PATH,
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load {_BASE_PATH}")
base = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = base
_SPEC.loader.exec_module(base)


def _install_inference_timer(policy: Any) -> list[float]:
    """Time each _query_act call and print the duration when it returns."""
    query = getattr(policy, "_query_act", None)
    durations: list[float] = []
    if not callable(query):
        print(
            "[Inference] Policy has no _query_act; inference time is not recorded.",
            flush=True,
        )
        policy.inference_times_s = durations
        return durations

    def timed_query(observation: Any) -> Any:
        started = time.perf_counter()
        chunk = query(observation)
        elapsed = time.perf_counter() - started
        durations.append(elapsed)
        print(
            f"[Inference] #{len(durations)} finished in {elapsed * 1000.0:.3f} ms",
            flush=True,
        )
        return chunk

    policy._query_act = timed_query
    policy.inference_times_s = durations
    return durations


def _chunk_action_index(policy: Any) -> int | None:
    """Chunk step just returned by predict(), or None if the policy has no cache."""
    start = getattr(policy, "cached_chunk_start", None)
    step = getattr(policy, "t", None)
    if start is None or step is None:
        return None
    return int(step) - 1 - int(start)


def _wait_for_continue(
    stop_event: threading.Event,
    executed: int,
    query_frequency: int,
) -> None:
    print(
        f"[Pause] Executed {executed} actions "
        f"(query_frequency={query_frequency}). "
        "No further inference or servoJ until you type continue.",
        flush=True,
    )
    while not stop_event.is_set():
        try:
            line = input("[Pause] Type continue: ")
        except EOFError:
            print("[Pause] EOF. Stopping.", flush=True)
            stop_event.set()
            return
        if line.strip() == "continue":
            print("[Pause] continue received. Starting the next inference.", flush=True)
            return
        print("[Pause] Still waiting. Type continue.", flush=True)


def run(args: base.argparse.Namespace) -> int:
    policy = base.load_policy(args.policy)
    inference_times = _install_inference_timer(policy)
    query_frequency = int(getattr(policy, "query_frequency", 0) or 0)
    if query_frequency <= 0:
        raise ValueError("policy query_frequency must be > 0")

    if args.dry_run:
        observation = base._dry_run_observation()
        parsed = base.parse_action(base.call_policy(policy, observation))
        action_index = _chunk_action_index(policy)
        if action_index is None:
            action_index = 0
        summary = {
            side: {
                "joints_rad": values[0].tolist(),
                "hand_open": values[1],
            }
            for side, values in parsed.items()
        }
        print(f"[Dry-run] Parsed policy action: {summary}")
        print(f"[Action] execute index={action_index}", flush=True)
        print(
            f"[ServoJ] not sent (dry-run), action index={action_index}",
            flush=True,
        )
        return 0

    stop_event = threading.Event()
    arms: dict[str, base.PolicyArm] = {}
    hands: base.PolicyHands | None = None
    force_source: base.ForceSource | None = None
    camera_source: base.RealSenseCameraSource | None = None
    input_logger: base.PolicyInputLogger | None = None
    force_logger: base.ForceCsvLogger | None = None
    return_code = 0
    try:
        if not args.no_force_torque:
            force_source = base.ForceSource(args, stop_event)
            force_source.start()
        if not args.no_camera:
            camera_source = base.RealSenseCameraSource(
                stop_event,
                args.camera_scale,
                args.realsense_serial,
                args.camera_timeout,
            )
            camera_source.start()
            if camera_source.wait_for_frame(args.camera_timeout) is None:
                raise RuntimeError("camera did not provide a frame before timeout")

        if args.skip_hands:
            print(
                "[Hands] Skipped: no hand ports will be opened or checked; "
                "16D hand observation placeholders are used."
            )
        else:
            hands = base.PolicyHands(args)
            hands.start(read_only=args.no_control)
        api = base._import_diana_api()
        arms = {
            "right": base.PolicyArm(
                "right",
                args.right_arm_ip,
                api,
                args.max_joint_step_rad,
                1.0 / args.rate_hz,
                args.servo_ah_t,
                args.servo_gain,
                args.allow_limit_query_failure,
            ),
            "left": base.PolicyArm(
                "left",
                args.left_arm_ip,
                api,
                args.max_joint_step_rad,
                1.0 / args.rate_hz,
                args.servo_ah_t,
                args.servo_gain,
                args.allow_limit_query_failure,
            ),
        }
        arms["right"].connect(read_only=args.no_control)
        arms["left"].connect(read_only=args.no_control)
        left_startup_joints = arms["left"].joints.copy()
        if args.no_control:
            print("[Run] No-control mode: no arm/hand commands will be sent.")
        else:
            print(
                "[Run] No preset initial pose. Right arm follows model action[0:7]; "
                "left arm holds its measured startup pose."
            )

        print(
            f"[Run] Test loop at {args.rate_hz:.1f} Hz. "
            f"Pause after {query_frequency} actions until 'continue'. "
            "qpos is not printed. Press Ctrl+C to stop.",
            flush=True,
        )
        if args.input_log:
            input_logger = base.PolicyInputLogger(
                args.input_log,
                camera_scale=args.camera_scale,
            )
            input_logger.set_force_baseline(
                None if force_source is None else force_source.baseline
            )
            print(f"[Input-log] Recording policy inputs to {input_logger.path}")
        if args.force_log:
            force_logger = base.ForceCsvLogger(args.force_log)
            if force_source is None:
                print(
                    "[Force-log] No force sensor; CSV will record the zero force input."
                )
            print(
                "[Force-log] Recording raw right-arm force to "
                f"{force_logger.path}"
            )
            base._install_force_log_sigint(force_logger, stop_event)
        period = 1.0 / args.rate_hz
        next_tick = time.monotonic()
        start_time = next_tick
        previous_time = next_tick
        previous_hand: dict[str, float | None] = {side: None for side in base.SIDES}
        executed_in_batch = 0

        while not stop_event.is_set():
            if executed_in_batch >= query_frequency:
                _wait_for_continue(stop_event, executed_in_batch, query_frequency)
                if stop_event.is_set():
                    break
                executed_in_batch = 0
                previous_time = time.monotonic()
                next_tick = previous_time

            now = time.monotonic()
            dt = max(now - previous_time, 1e-6)
            observation = base.build_observation(
                arms,
                hands,
                force_source,
                camera_source,
                now - start_time,
                previous_hand,
                dt,
            )
            if input_logger is not None and force_source is not None:
                input_logger.set_force_baseline(force_source.baseline)
            log_row = None if input_logger is None else input_logger.append(observation)
            if force_logger is not None:
                force_logger.append(observation["timestamp"], observation["force"])
            action = base.parse_action(base.call_policy(policy, observation))
            if input_logger is not None:
                input_logger.set_raw_hand_action(
                    log_row,
                    getattr(policy, "last_raw_hand_action", None),
                )
                flat_action = base.np.concatenate(
                    [
                        action["right"][0],
                        base.np.asarray([float(action["right"][1])], dtype=base.np.float32),
                        action["left"][0],
                        base.np.asarray([float(action["left"][1])], dtype=base.np.float32),
                    ]
                ).astype(base.np.float32, copy=False)
                input_logger.set_action(log_row, flat_action)
            action_index = _chunk_action_index(policy)
            if action_index is None:
                action_index = executed_in_batch
            inference_id = len(inference_times)
            print(
                f"[Action] inference=#{inference_id} execute index={action_index}",
                flush=True,
            )
            if not args.no_control:
                arms["right"].command(action["right"][0])
                print(
                    f"[ServoJ] inference=#{inference_id} sent action index={action_index}",
                    flush=True,
                )
                arms["left"].command(left_startup_joints)
                if hands is not None:
                    hands.apply_action(action)
            else:
                print(
                    f"[ServoJ] inference=#{inference_id} not sent (no-control), "
                    f"action index={action_index}",
                    flush=True,
                )
            executed_in_batch += 1

            previous_time = now
            next_tick += period
            remaining = next_tick - time.monotonic()
            if remaining > 0.0:
                stop_event.wait(remaining)
            elif -remaining > period:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print("\n[Run] Ctrl+C received; saving force log.", flush=True)
        if force_logger is not None:
            try:
                force_logger.save(reason="Ctrl+C")
            except Exception as exc:
                print(f"[Force-log] save failed: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"[Run] Policy deployment failed: {exc}", file=sys.stderr)
        return_code = 1
    finally:
        stop_event.set()
        if input_logger is not None:
            try:
                input_logger.close()
            except Exception as exc:
                print(f"[Input-log] close failed: {exc}", file=sys.stderr)
        if force_logger is not None:
            try:
                force_logger.save(reason="shutdown")
                force_logger.close()
            except Exception as exc:
                print(f"[Force-log] close failed: {exc}", file=sys.stderr)
        for arm in reversed(list(arms.values())):
            try:
                arm.cleanup()
            except Exception as exc:
                print(f"[Arm] cleanup failed: {exc}", file=sys.stderr)
        if hands is not None:
            hands.stop()
        if force_source is not None:
            force_source.stop()
        if camera_source is not None:
            camera_source.stop()
    return return_code


def main(argv: list[str] | None = None) -> int:
    args = base.parse_args(argv)
    if args.check_dependencies:
        return base.check_dependencies(args)
    try:
        return run(args)
    except (AttributeError, FileNotFoundError, ImportError, TypeError, ValueError) as exc:
        print(f"[Policy] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
