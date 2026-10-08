# Quest 3 bare-hand teleoperation

This path replaces the controller-mounted Dexmo glove as the operator input. It does
not replace the serial robot hands themselves.

`QuestBareHandTeleop` can also use bare Touch controllers without the Dexmo glove:
controller pose drives the wrist, the index trigger adjusts translation sensitivity,
the face buttons drive hand closure, and the grip trigger must remain held during
teleoperation.

The original `dexmoTeleop.cs` and `combined_teleop.py` are unchanged. The new files are:

- `QuestBareHandTeleop.cs`: Quest wrist pose and finger tracking in Unity
- `bare_hand_combined_teleop.py`: camera, serial robot hands, Diana arms, and recording
- `test_bare_hand_combined_teleop.py`: non-hardware packet and argument tests

## Data path

Each enabled Quest hand produces two UDP streams:

| Side | Wrist pose | Finger commands |
| --- | ---: | ---: |
| Left | 5005 | 5015 |
| Right | 5006 | 5016 |

The wrist packet remains the existing seven little-endian floats used by `teleop3.py`.
The finger packet is a 32-byte versioned packet containing six commands in this order:

1. thumb rotation
2. thumb bend
3. index bend
4. middle bend
5. ring bend
6. pinky bend

Every finger command is validated in the range 0 to 90 degrees before it reaches the
serial robot-hand controller.

## Unity setup

1. Put `QuestBareHandTeleop.cs` in the Unity project's `Assets` folder.
2. Enable hand tracking in the Meta/Oculus project settings and set the hand-tracking
   support mode to `Controllers And Hands` or `Hands Only`.
3. Keep the existing body `OVRSkeleton`, which supplies the chest reference.
4. Add left and right hand objects containing `OVRHand` and hand `OVRSkeleton`
   components. Their skeleton types must be `HandLeft` and `HandRight`.
5. Add `QuestBareHandTeleop` to a scene object and assign the body skeleton, both
   `OVRHand` components, both hand skeletons, and the optional TextMeshPro status text.
6. Disable or remove the `DexmoBodyTrackingServer` component. Both components cannot
   bind pose ports 5005 and 5006 at the same time.
7. Set `Enable Left` and `Enable Right` to match the Python side selection.

Quest Link must be running and the headset must be worn for hand tracking. The Dexmo
desktop server and physical Dexmo gloves are not used by this path.

## Start and stop

Start the selected Python runner before entering Play mode in Unity:

```powershell
python bare_hand_combined_teleop.py
python bare_hand_combined_teleop.py --left
python bare_hand_combined_teleop.py --right
```

To make startup hold the arms where they are currently positioned, run
`python print_joint.py` first. It saves both live seven-joint readings to
`initial_arm_joints.json`; the next bare-hand teleop run loads that file
automatically. If the file is absent or invalid, the built-in initial pose is used.

Hold an index-finger pinch on every enabled hand for 1.5 seconds, then release. After
the preparation and chest-reference calibration, wrist and finger commands start
together. Repeat the gesture to stop.

Keep both hands and the upper body visible and still during the calibration countdown.
The Python receiver sends a handshake once per second, so Unity and Python can be
started in either order.

## Touch controller mode

1. In Meta XR project settings, set Hand Tracking Support to `Controllers And Hands`.
2. Enable `Use Controller Input` on `QuestBareHandTeleop`.
3. Assign `Camera Rig`, or leave it empty and the component will find the active
   `OVRCameraRig`. Pose override fields are optional.
4. Leave `Require Both Grip Triggers` enabled for bilateral control. For one-side
   control, disable the unused side; only the enabled controller grip is required.

The index trigger is analog: motion uses `Movement Scale Trigger Released` with no
press and approaches `Movement Scale Trigger Pressed` at full press. `Movement Scale
Curve` controls the smooth interpolation between them; `Index Trigger Open Value` and
`Index Trigger Closed Value` define the useful trigger range. Scaling is applied to
position and rotation increments, so changing trigger pressure while stationary does
not move or rotate the robot.

By default, click X to toggle the left hand and A to toggle the right hand. The first
click closes that hand and the next click opens it. `Controller Hand Closed Angle` and
`Controller Hand Open Angle` set the two targets from 0 to 90 degrees (defaults: 90 and
0). Holding a button does not toggle repeatedly. Set `Left Hand Button` to use X, Y, or
either button, and `Right Hand Button` to use A, B, or either button. The selected
controller only affects its corresponding robot hand. Each new teleoperation session
starts with both controller hand commands open, while Python fixes thumb rotation at 90
degrees.

Hold the required grip trigger(s) past `Grip Press Threshold` to start and continue
teleoperation. Releasing below `Grip Release Threshold` stops teleoperation, including
during the preparation countdown. The two thresholds provide hysteresis near the grip
activation point.

Controller position/rotation offsets are independent from the bare-hand wrist offsets.
Use the controller offset fields to align the Touch controller frame with the robot tool
frame. Rotation is relative: the controller orientation when control starts maps to the
robot's current orientation, and subsequent controller rotation is accumulated as
trigger-scaled deltas.
In controller debug mode, all six `cmd` columns show the current button command.

By default, a Quest command gap longer than 0.35 seconds opens the corresponding robot
hand. To retain the last commanded grasp instead, use:

```powershell
python bare_hand_combined_teleop.py --hold-on-tracking-loss
```

Choose this explicitly based on the object and work-cell risk: opening can drop a held
object, while holding can retain force after operator tracking is lost.

## Calibration

Test with low robot speed and no payload first.

- `Left/Right Wrist Position Offset` moves the command origin in the tracked wrist's
  local frame.
- `Left/Right Wrist Rotation Offset Euler` aligns the Quest wrist axes with the robot
  tool frame. Tune one axis at a time while the hand is held in the desired neutral pose.
- The per-finger open and closed angle fields describe each human digit's measured bend
  range. With `Show Finger Debug` enabled, the panel continuously shows columns
  `TR TB I M R P`, a `raw` human-angle row, and a mapped `cmd` row. Record each raw
  `I/M/R/P` value once with a flat palm and once with a closed fist, then enter those
  values in the matching fields. Debug sampling while control is idle never sends a
  command to the robot.
  Reduce a closed threshold if that robot finger does not fully close; increase it if it
  closes too early.
- Thumb rotation uses the angle between the thumb and index-base directions. Its default
  calibration is reversed (`65` open, `20` closed) intentionally.
- `Robot Open Angle` and `Robot Closed Angle` limit the commanded actuator range. Begin
  with a reduced closed angle if the mechanism or grasp has not been characterized.

Left and right hands currently share the per-finger thresholds. If the two tracked hands
differ materially, calibrate for the more conservative range or duplicate the fields per
side before operating around payloads.

## Native force control

Robot hands always use the firmware's native tactile force-control mode. Quest finger
tracking selects the grasp/release gesture; the firmware stops each finger at its
configured tactile threshold and manages the closing motion. Host-side continuous angle
control and the legacy tactile angle limiter are not available in this runner.

The per-side force parameters can be tuned with `--left-native-force-threshold`,
`--right-native-force-threshold`, `--left-native-force-speed`, and their right-hand
equivalents. `--*-native-force-trigger-angle` starts a grasp and
`--*-native-force-release-angle` releases it. Each new Quest session first moves the
hand to its configured native-force initial angles.

## Recording and options

Recording writes directly to one HDF5 episode. State datasets are appended at the
recording rate, and the ZED thread appends the matching left/right RGB images to the
same file. Each state sample supplies a monotonic timestamp target; the recorder picks
the closer of the first frame at or after that target and the immediately preceding
frame. Episode close drains all requested images before closing the HDF5 file and
showing the Quest save/discard prompt. The HDF5 episode and matching MP4 are
discarded by default; only an explicit Quest `SAVE` command retains them. The
next teleoperation session is armed after this decision is received.

To reduce storage, recording removes the top third of each camera frame and resizes
the remaining image to 50% width and height. Use `--record-image-scale` to select a
scale greater than 0 and at most 1.

```powershell
python bare_hand_combined_teleop.py
python bare_hand_combined_teleop.py --left --record bare_left.hdf5
python bare_hand_combined_teleop.py --right --record bare_right.hdf5
```

Recording is enabled by default and automatic files use the
`episode_YYYYMMDD_HHMMSS.hdf5` naming scheme; use `--no-record` to disable it.
Override the left sensor port with `--left-force-torque-port` or the right sensor
port with `--force-torque-port`.

The episode contains `observations/qpos`, `qvel`, `force`, `tactile`, split RGB
overview images, `action`, and `timestamp`. No intermediate CSV or JPEG files are
created. Image capture does not require a TCP camera viewer. The legacy
`--convert-recording path/to/episode.csv` command remains available for old recordings.

The force/torque sensors default to COM4 (right) and COM6 (left) at 230400 baud with
8E1 framing. Override their ports with `--force-torque-port` and
`--left-force-torque-port`, or override the baud rate with `--force-torque-baud`.
HDF5 writing waits for fresh valid hand, tactile, arm, and force/torque measurements;
`--force-torque-timeout` sets the
maximum allowed force/torque sample age.

Use `python bare_hand_combined_teleop.py --help` for robot IPs, serial ports, UDP ports,
timeout behavior, and other options. Allow UDP 5005, 5006, 5015, and 5016 through the
host firewall when Unity and Python are not both using localhost.

Run the non-hardware checks with:

```powershell
python -m unittest -v test_bare_hand_combined_teleop.py
python bare_hand_combined_teleop.py --check-dependencies
```

## Low-latency operation

For a responsiveness test, run without disk recording or MP4 encoding:

```powershell
python bare_hand_combined_teleop.py --no-record --no-record-video
```

The arm servo loop is independent of recording I/O, but recording still adds
camera, serial, and disk load to the machine. If the actual Unity frame/sample
rate is 30 Hz, keep it at a stable 30 Hz; a target value of 72 cannot create
packets when the application is only rendering 30 frames per second. Leave
`Disable VSync For Teleoperation` enabled and start with `Position Response`,
`Rotation Response`, and `Finger Response` around 30. Higher response values
reduce filter delay but expose more hand-tracking jitter. If the Unity status
shows `TRACKING LOST`, fix Quest tracking or lighting first; increasing the
filter cannot correct missing samples.
