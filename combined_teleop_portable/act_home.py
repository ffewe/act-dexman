"""Run the collection Home solver in its own venv. Only the parent owns the arms."""
from collections import deque
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

import numpy as np
import yaml

SIDES = ("left", "right")  # collection planner order, independent of ACT order
TOLERANCE = 0.02


def home_config(root):
    raw = yaml.safe_load((root / "configs/home_pose.yaml").read_text())
    targets = {side: np.asarray(raw[side], dtype=float) for side in SIDES}
    if any(q.shape != (7,) or not np.isfinite(q).all() for q in targets.values()):
        raise ValueError("Invalid home_pose.yaml joint targets")
    velocity = float(raw["move_j_vel"])
    acceleration = float(raw["move_j_acc"])
    if not all(np.isfinite(x) and x > 0 for x in (velocity, acceleration)):
        raise ValueError("Invalid move_j_vel or move_j_acc in home_pose.yaml")
    return targets, velocity, acceleration


def _worker(fd):
    root = Path.cwd()
    sys.path[:0] = [str(root / "packages" / pkg) for pkg in (
        "lerobot_teleoperator_quest", "lerobot_robot_dexh13", "lerobot_robot_dexman")]
    from lerobot_teleoperator_quest.motion.motion import ArmMotionPlanner, QuestBimanualConfig

    motion = yaml.safe_load((root / "configs/motion.yaml").read_text())
    config = QuestBimanualConfig(
        mjcf_path=str(root / motion["mjcf_file"]), posture_policy=motion["posture_policy"],
        home_pose_path=str(root / "configs/home_pose.yaml"),
        bounds_path=str(root / "configs/workspace_bounds.yaml"))
    planner = ArmMotionPlanner(SIDES, config=config)
    with socket.socket(fileno=fd) as sock, sock.makefile("rb") as stream:
        def reply(data):
            sock.sendall((json.dumps(data, allow_nan=False) + "\n").encode())

        reply(planner.teleop.ik.home_q.tolist())
        for line in stream:
            packet = json.loads(line)
            obs = {side: np.asarray(packet["arms"][side]) for side in SIDES}
            if "hand_goal" in packet:
                limited = planner.teleop.ik.limit_hand_steps(
                    np.concatenate([obs[s] for s in SIDES]), packet["hands"], packet["hand_goal"])
                reply({side: q.tolist() for side, q in limited.items()})
                continue
            planner.set_hand_observations(packet["hands"])
            # Sample the nominal joint path with the other arm held fixed.
            ik = planner.teleop.ik
            q = np.concatenate([obs[s] for s in SIDES])
            goal = q.copy()
            index = SIDES.index(packet["move_side"]) * 7
            goal[index:index+7] = ik.home_q[index:index+7]
            if not packet["authorized"] or not ik._joint_limits_are_safe(q) or not ik._joint_limits_are_safe(goal):
                reply(False)
                continue
            count = max(1, int(np.ceil(np.max(abs(goal - q)) / 0.04)))
            start = q
            for end in np.linspace(q, goal, count + 1)[1:]:
                if not ik._collision_segment_is_safe(start, end, ik._collision_distances(start)):
                    reply(False)
                    break
                start = end
            else:
                reply(True)


@contextmanager
def home_solver(root, targets):
    python = root / ".venv/bin/python"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    with _channel() as (parent, child):
        with subprocess.Popen([str(python), "-B", str(Path(__file__).resolve()), str(child.fileno())],
                              pass_fds=(child.fileno(),), cwd=root, env=env) as proc:
            child.close()
            try:
                parent.settimeout(30)
                with parent.makefile("rb") as stream:
                    def receive():
                        line = stream.readline()
                        if not line:
                            raise RuntimeError("Dexman Home solver exited or rejected the route")
                        return json.loads(line)

                    if not np.array_equal(receive(), np.concatenate([targets[s] for s in SIDES])):
                        raise RuntimeError("Home planner and YAML targets disagree")
                    parent.settimeout(0.1)

                    def propose(arms, hands, authorized, *, hand_goal=None, move_side=None):
                        data = dict(arms=arms, hands=hands, authorized=authorized, move_side=move_side)
                        if hand_goal is not None:
                            data["hand_goal"] = hand_goal
                        parent.sendall((json.dumps(data, allow_nan=False) + "\n").encode())
                        return receive()
                    yield propose
            finally:
                parent.close()
                if proc.poll() is None:
                    proc.terminate()


@contextmanager
def _channel():
    parent, child = socket.socketpair()
    with parent, child:
        yield parent, child


def hand_error(sample):
    return float(np.max(np.abs(sample["active_rad"] - sample["home_active_rad"])))


def hands_ready(feedback):
    return all(hand_error(feedback[s]) <= 0.05 and 0 <= feedback[s]["hand_open"] <= 0.05
               for s in SIDES)


def check_open(feedback):
    if not hands_ready(feedback):
        raise RuntimeError("Hands outside the collection start pose; stopping before inference")


def _tracking_error(feedback, previous, names):
    """Compare fresh measurements with the last SDK-acknowledged target."""
    worst = 0.0
    detail = ""
    for side, command in previous.items():
        sample = feedback[side]
        actual = sample["active_rad"]
        error = abs(command - actual)
        i = int(np.argmax(error))
        if error[i] > worst:
            worst = float(error[i])
            detail = (f"{side} {names[i]} measured={actual[i]:.4f} "
                      f"command={command[i]:.4f} home={sample['home_active_rad'][i]:.4f} "
                      f"error={worst:.4f} rad")
    return worst, detail


def restore_hands(arms, hands, propose, args, stop_event, deadline):
    """Keep arms stationary while restoring the recorded controller-open pose."""
    if args.no_control or not args.workspace_clear:
        raise RuntimeError("Hand Home requires live mode and a clear workspace")
    print("[Home] Restoring both hands to controller-open posture.")
    for client in hands.clients.values():
        client.hold()
    commands = {}
    # HOLD can still be settling immediately after enable. Establish the
    # reference from distinct samples spanning at least 120 ms.
    history = {s: deque(maxlen=8) for s in SIDES}
    baseline = {}
    stable_since = time.monotonic()
    settle_deadline = min(deadline, stable_since + 2.0)
    stamps = {}
    last_progress = {}
    best = {}
    good = 0
    indices = hands.active_indices
    while not stop_event.is_set() and time.monotonic() < deadline:
        start = time.monotonic()
        feedback = hands.feedback()
        for side in SIDES:
            stamp = feedback[side]["sample_ns"]
            if stamp <= stamps.get(side, 0) or not 0 <= time.monotonic_ns() - stamp <= 100_000_000:
                raise RuntimeError(f"{side} stale joint feedback during hand Home")
            stamps[side] = stamp
            history[side].append((stamp, feedback[side]["active_rad"].copy()))
            arm = arms[side]
            arm.feedback()
            if arm.api.isCollision(ipAddress=arm.ip) or np.max(abs(arm.velocities)) > 0.02:
                raise RuntimeError(f"{side} collision or arm moving during hand Home")

        if not commands:
            for client in hands.clients.values():
                client.heartbeat()
            if start >= settle_deadline:
                raise RuntimeError("Hand feedback did not settle in HOLD; no Home command sent")
            if not baseline or any(np.max(abs(feedback[s]["active_rad"] - baseline[s])) > 0.01
                                   for s in SIDES):
                baseline = {s: feedback[s]["active_rad"].copy() for s in SIDES}
                stable_since = start
            if start - stable_since < 0.12 or any(len(history[s]) < 3 for s in SIDES):
                stop_event.wait(max(0, start + 0.03 - time.monotonic()))
                continue
            if hands_ready(feedback):
                print("[Home] Both hands already at start pose; retaining HOLD.")
                return
            # Check the complete configured pose once. Never turn a raw measured
            # angle outside the CAD range into an intermediate motor target.
            before, after = {}, {}
            for side in SIDES:
                sample = feedback[side]
                goal = np.asarray(sample["home_active_rad"], dtype=float)
                if goal.shape != (13,) or not np.isfinite(goal).all():
                    raise ValueError(f"{side} invalid hand Home target")
                commands[side] = goal.copy()
                if "thumb_joint2" in hands.active_names:
                    thumb = hands.active_names.index("thumb_joint2")
                    print(f"[Home] {side} thumb_joint2 measured={sample['active_rad'][thumb]:.4f} "
                          f"target={goal[thumb]:.4f} rad", flush=True)
                logical = sample["logical_rad"].copy()
                before[side] = logical.tolist()
                logical[indices] = goal
                after[side] = logical.tolist()
                best[side] = abs(sample["active_rad"] - goal)
                last_progress[side] = start
            measured = {s: arms[s].joints.tolist() for s in SIDES}
            checked = propose(measured, before, args.workspace_clear, hand_goal=after)
            for side in SIDES:
                q = np.asarray(checked[side], dtype=float)
                if q.shape != (16,) or not np.allclose(q[indices], commands[side], atol=1e-7, rtol=0):
                    raise RuntimeError(f"{side} hand Home path rejected by model")
            for side in SIDES:
                now = time.monotonic()
                if stop_event.is_set() or now >= deadline or now - start > 0.1:
                    raise RuntimeError("Hand Home interrupted, timed out or stale")
                client = hands.clients[side]
                receipt = client.command(commands[side], require_immediate=True)
                if receipt.get("sdk_applied") is not True:
                    raise RuntimeError(f"{side} hand Home command not applied")
                client.hold()
                reported = receipt.get("state", {}).get("sdk_target_rad")
                if reported is not None and not np.allclose(reported, commands[side], atol=1e-6, rtol=0):
                    raise RuntimeError(f"{side} SDK target differs from requested Home angles")
            print("[Home] Sent both 13-joint targets once; waiting for measured arrival.")
        else:
            for side in SIDES:
                hands.clients[side].heartbeat()
                errors = abs(commands[side] - feedback[side]["active_rad"])
                if np.any(errors > best[side] + 0.10):
                    i = int(np.argmax(errors - best[side]))
                    trace = ", ".join(f"{(ts-stamps[side])/1e6:.0f}ms={q[i]:.4f}"
                                      for ts, q in history[side])
                    raise RuntimeError(
                        f"Hand Home tracking limit exceeded: {side} {hands.active_names[i]} "
                        f"target={commands[side][i]:.4f} measured={feedback[side]['active_rad'][i]:.4f} "
                        f"error={errors[i]:.4f} best={best[side][i]:.4f} "
                        f"increase={errors[i] - best[side][i]:.4f} rad; history [{trace}]")
                if errors.max() <= 0.05 or best[side].max() - errors.max() >= 0.005:
                    last_progress[side] = start
                    best[side] = np.minimum(best[side], errors)
                elif start - last_progress[side] >= 1.0:
                    _, detail = _tracking_error(feedback, {side: commands[side]}, hands.active_names)
                    raise RuntimeError(f"Hand Home stalled for 1 s: {detail}")
            good = good + 1 if hands_ready(feedback) else 0
            if good >= 3:
                print("[Home] Both hands settled; starting arm Home.")
                return
        stop_event.wait(max(0, start + 0.03 - time.monotonic()))
    raise RuntimeError("Hand Home timed out or interrupted; inference cancelled")


def verify_start(arms, targets):
    for side in SIDES:
        arm = arms[side]
        if (np.max(abs(arm.joints - targets[side])) > TOLERANCE
                or np.max(abs(arm.velocities)) > 0.02):
            raise RuntimeError(f"{side} arm is not stationary at Home")


def _poll_home(arms, hands, moving):
    for client in hands.clients.values():
        client.heartbeat()
    feedback = hands.feedback()
    check_open(feedback)
    states = {}
    for side in SIDES:
        arm = arms[side]
        arm.feedback()
        if arm.api.isCollision(ipAddress=arm.ip):
            raise RuntimeError(f"{side} collision during MoveJ Home")
        state = arm.api.getRobotState(ipAddress=arm.ip)
        if state not in (0, 2):
            raise RuntimeError(f"{side} unexpected robot state {state} during MoveJ Home")
        if side != moving and (state != 2 or np.max(abs(arm.velocities)) > 0.02):
            raise RuntimeError(f"{side} arm not stationary before/during MoveJ Home")
        states[side] = state
    return feedback, states


def _check_deadline(stop_event, deadline):
    if stop_event.is_set() or time.monotonic() >= deadline:
        raise RuntimeError("MoveJ Home timed out or interrupted; inference cancelled")


def _movej_home(arms, hands, targets, propose, args, stop_event, deadline, velocity, acceleration):
    for side in SIDES:
        _check_deadline(stop_event, deadline)
        feedback, _ = _poll_home(arms, hands, None)
        arm = arms[side]
        target = targets[side]
        if np.any(target < arm.lower) or np.any(target > arm.upper):
            raise RuntimeError(f"{side} MoveJ Home exceeds joint limits")
        if np.max(abs(arm.joints - target)) > TOLERANCE:
            measured = {s: arms[s].joints.tolist() for s in SIDES}
            logical = {s: feedback[s]["logical_rad"].tolist() for s in SIDES}
            if propose(measured, logical, args.workspace_clear, move_side=side) is not True:
                raise RuntimeError(f"{side} MoveJ Home path rejected by model")
            _check_deadline(stop_event, deadline)
            print(f"[Home] {side} MoveJ v={velocity} a={acceleration}", flush=True)
            # DianaApi.moveJ wraps the bool from moveJToTarget in message()
            # again, incorrectly treating False as a nonnegative result.
            if not arm.api.moveJToTarget(target.tolist(), velocity, acceleration, ipAddress=arm.ip):
                raise RuntimeError(f"{side} MoveJ Home rejected at {arm.ip}")
        good = 0
        while good < 3:
            stop_event.wait(0.02)
            _check_deadline(stop_event, deadline)
            _, states = _poll_home(arms, hands, side)
            settled = (states[side] == 2 and np.max(abs(arm.joints - target)) <= TOLERANCE
                       and np.max(abs(arm.velocities)) <= 0.02)
            good = good + 1 if settled else 0
        print(f"[Home] {side} MoveJ Home verified.")
    _check_deadline(stop_event, deadline)
    verify_start(arms, targets)


def return_home(arms, hands, targets, propose, args, stop_event, velocity, acceleration):
    if args.no_control or not args.workspace_clear:
        raise RuntimeError("Home requires live mode and --workspace-clear")
    deadline = time.monotonic() + args.home_timeout
    restore_hands(arms, hands, propose, args, stop_event, deadline)
    for client in hands.clients.values():
        client.hold()
    try:
        _movej_home(arms, hands, targets, propose, args, stop_event, deadline, velocity, acceleration)
    except BaseException:
        for arm in arms.values():
            try:
                if not arm.api.stop(ipAddress=arm.ip):
                    print(f"[Home] Stop rejected at {arm.ip}", file=sys.stderr)
            except Exception as exc:
                print(f"[Home] Stop failed at {arm.ip}: {exc}", file=sys.stderr)
        raise
    print("[Home] Both arms settled; waiting for a new camera frame.")


if __name__ == "__main__":
    _worker(int(sys.argv[1]))
