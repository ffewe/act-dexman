# Real-time policy deployment

`bare_hand_combined_policy.py` is the deployment entry point. It keeps
`bare_hand_combined_teleop.py` unchanged for human teleoperation and uses the
same hardware data sources and HDF5 state layout for a trained policy.

## Policy interface

Pass a Python module or file with `--policy`. The loader accepts any of these:

```python
# policy.py
class Policy:
    def __call__(self, observation):
        return {
            "right": {"joints": observation["sides"]["right"]["joints"],
                      "hand_open": True},
            "left": {"joints": observation["sides"]["left"]["joints"],
                      "hand_open": True},
        }
```

The module may instead define `load_policy()`, `predict(observation)`, or
`act(observation)`. A class/object with `predict` or `act` is also accepted.
The optional `reset()` method is called once before hardware starts.

The observation mapping contains:

| Key | Shape/content |
| --- | --- |
| `qpos` | `float32[16]`, right arm 7 joints + hand-open, then left |
| `qvel` | `float32[16]`, joint angular velocities + binary hand-state velocities |
| `force` | `float32[12]`, right then left baseline-relative force/torque |
| `tactile` | `float32[2, 5, 16]`, raw taxels, right then left |
| `images` | Cropped/scaled RGB `overview_left` and `overview_right` arrays |
| `timestamp` | Elapsed seconds since deployment started |
| `sides` | Per-side joints, velocities, TCP pose, hand angles, aggregate tactile, taxels, and hand state |
| `hand_angles_deg`, `hand_tactile_aggregate`, `hand_taxels` | Per-side measured hand feedback aliases |

The standard action is a flat 16-value `qpos`-layout vector. A structured
mapping is usually clearer:

```python
{
    "right": {"joints": [0.0] * 7, "hand_open": True},
    "left": {"joints": [0.0] * 7, "hand_open": False},
}
```

Arm joints are radians. The hand state is binary: open (`True`, `1`, `"open"`)
or closed (`False`, `0`, `"close"`). The runner clips arm targets to the
controller-reported joint limits and limits each servo cycle's joint step.

## Run

First validate the policy without connecting hardware:

```powershell
python .\bare_hand_combined_policy.py --policy .\policy.py --dry-run
```

Then deploy with all recorded data sources enabled:

```powershell
python .\bare_hand_combined_policy.py --policy .\policy.py
```

Use `--no-camera` or `--no-force-torque` only when the trained policy was
explicitly designed to accept missing/zero values. `--allow-limit-query-failure`
is provided for bench simulation only; production deployment should keep the
default strict joint-limit query.

## Diana API choice

The script uses `DianaApi.servoJ` for the repeated real-time loop. The API
manual specifies radians for joint positions, a short motion time, `ah_t` in
the 0.03-0.2 second range, and a gain of 100-2000. `moveJToTarget` is not used
for the control loop because it is an asynchronous one-shot MoveJ endpoint.
