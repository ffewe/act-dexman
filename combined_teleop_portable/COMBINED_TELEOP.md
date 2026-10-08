# Combined teleoperation runner

`combined_teleop.py` starts and verifies the hardware in this order:

1. ZED camera and TCP image server
2. Selected serial hand(s), hand data source, and tactile UDP server
3. Selected Diana arm(s)

Any failed check stops startup and closes devices that were already opened. The original
`zed_streamer.py`, `connect2.py`, and `teleop3.py` files are unchanged.

The runner adapts Diana's `requireHandlingError()` result to the boolean convention used
by `teleop3.py`. If the controller firmware reports that this optional generic method is
unsupported, the runner disables that poll after its first attempt. Joint position,
joint velocity, pose timeout, motion-envelope, and servo-failure checks remain enabled.
On Windows it also preloads `bin/GenericAlgorithm.dll`, which `servoL_ex()` resolves
lazily, while keeping the process working directory unchanged.

## Commands

Both sides:

```powershell
python combined_teleop.py
```

Only the left or right hand/arm pair:

```powershell
python combined_teleop.py -l
python combined_teleop.py -r
```

Record to an automatic timestamped CSV under `recordings/`:

```powershell
python combined_teleop.py -l --record
```

Record to a chosen file at a chosen sample rate:

```powershell
python combined_teleop.py -r --record right_run.csv --record-hz 20
```

The CSV contains measured hand angles from `SerialHandController.read_angles()`,
normalized tactile values, measured arm joint positions, measured arm TCP pose, and the
arm TCP command pose for each active side. The CSV file and recording clock start only
after every selected side has a valid measured hand-angle frame, a current valid Unity
arm pose packet, and successful finite Diana joint/TCP feedback. Invalid samples after
startup are skipped; command angles are not used as a fallback.

Run `python combined_teleop.py --help` for serial ports, robot IPs, and network-port
overrides. Run the non-hardware dependency check with:

```powershell
python combined_teleop.py --check-dependencies
```

## Portable installation

Python packages and wheels are deliberately not included in the portable folder. Use
64-bit Python and install the packages listed in `requirements-combined.txt`. A
`pyzed-5.1-cp313-cp313-win_amd64.whl` wheel specifically requires 64-bit CPython 3.13
on Windows and ZED SDK 5.1. Obtain the wheel matching the target Python version, OS,
CPU architecture, and installed ZED SDK from Stereolabs.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-combined.txt
python -m pip install C:\path\to\matching-pyzed-wheel.whl
```

The following non-PyPI components must travel with the runner:

- `connect2.py`, `src/`, and `proto_util/` for the hand data protocol
- `teleop3.py` for arm control and safety behavior
- `bin/DianaApi.py` plus the vendor native libraries in `bin/`
- the Stereolabs ZED SDK runtime and a compatible `pyzed` package

The current `bin/` contains Windows Diana libraries. A Linux deployment needs the
vendor's matching `libDianaApi.so` and its native dependencies. Network/firewall access
must allow camera TCP 5000, hand source TCP 55555, tactile UDP 60000, pose UDP
5005/5006, and the configured Diana controller connections. Serial device names must be
changed from the Windows defaults (`COM9` and `COM8`) on other machines.
