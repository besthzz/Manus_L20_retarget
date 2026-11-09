# MANUS L20 Workflow

This workspace is scoped to the MANUS-to-LinkerHand L20 hand path. The same
launch files support `side:=left`, `side:=right`, and `side:=both`.

```text
MANUS SDK -> manus_ros2 -> ManusGlove/raw_nodes
          -> one canonical L20 25-point skeleton
          -> MANUS-L20 analytical retargeter / one AdaptiveOptimizerAnalytical problem
          -> canonical L20 uint8[20]
          -> MuJoCo or SDK adapter -> L20 CAN
```

## Build

```bash
./scripts/build.sh
```

`tools/setup_xr_env.sh` activates the `xr` Conda environment, sources ROS
Humble, and provides NumPy, SciPy, MuJoCo, NLopt, Pinocchio and PyYAML. The
workspace itself provides `manus_l20_retargeting`; no external retargeting
checkout is required.

Before building, run the read-only environment check from the repository root:

```bash
./scripts/doctor.sh sim
```

For the physical L20 and tactile path, use:

```bash
./scripts/doctor.sh hardware can0
```

The hardware check verifies the local SDK, ROS packages and CAN interface but
does not change CAN state or move the hand.

## Required Runtime Pieces

Both launch files start `manus_ros2/manus_data_publisher`, so both simulation
and hardware require MANUS SDK libraries, the MANUS message packages, and a
left/right `.mcal` calibration file. The launch selects the calibration file
from `MANUS_CALIBRATION_DIR`, or from `MANUS_LEFT_CALIBRATION` and
`MANUS_RIGHT_CALIBRATION`.

The shared software path requires:

```text
src/manus-l20-controller
src/manus-l20-retargeting
src/input_devices/manus_input/manus_ros2
src/input_devices/manus_input/manus_ros2_msgs
src/l20_description
src/manus_l20_bringup
```

The hardware path additionally requires the local `l20_driver` package and
`vendor/l20_sdk`. It also starts `l20_sdk_command_adapter` to convert the
canonical control layout to the installed SDK layout.

The MuJoCo path requires the side-specific L20 URDF and meshes, but does not
require CAN, `l20_driver`, or the SDK adapter.

## MuJoCo

Left hand:

```bash
./scripts/run.sh sim \
  side:=left \
  manus_layout:=l20_native_25 \
  thumb_sim_mode:=angles
```

Right hand:

```bash
./scripts/run.sh sim \
  side:=right \
  manus_layout:=l20_native_25 \
  thumb_sim_mode:=angles
```

`l20_native_25` is the only accepted layout. `angles` is the only accepted
MuJoCo thumb mode: the thumb keeps its calibrated continuous qpos while the
four long fingers use the L20 command mapping. MuJoCo never sends CAN.

Both hands can be started together with the same launch file:

```bash
./scripts/run.sh sim \
  side:=both \
  manus_layout:=l20_native_25 \
  thumb_sim_mode:=angles
```

Useful non-motion diagnostics are `filter_alpha`, `frame`, and the published
`/manus/{side}/l20_25_landmarks` and `/l20/{side}/sim_joint_states` topics.
They are not additional control paths.

## Hardware

Start with dry-run mode (`enable_l20_hardware:=false`) and verify the hand is
fixed, the MANUS skeleton is valid, and the software e-stop is available.

Left hand:

```bash
./scripts/run.sh hardware \
  side:=left \
  manus_layout:=l20_native_25 \
  enable_l20_hardware:=true \
  l20_can:=can0 \
  debug_thumb_command:=false
```

Right hand: use the same command with `side:=right`. Use `side:=both` to
start both hardware control paths together; by default both drivers receive
the shared `l20_can` interface and keep separate left/right command topics.
Use `l20_left_can:=...` and `l20_right_can:=...` when the hands use separate
CAN interfaces.

```bash
./scripts/run.sh hardware \
  side:=both \
  manus_layout:=l20_native_25 \
  enable_l20_hardware:=true \
  l20_can:=can0 \
  debug_thumb_command:=false
```

The dry-run command is identical except for
`enable_l20_hardware:=false`. The CAN interface must be configured for the
hand's documented bitrate before enabling hardware. `debug_thumb_command` is
only a rate-limited log switch and is not required for motion.

The controller's command safety limiter remains enabled. It applies the
per-slot bounds and `max_delta_per_cycle` from `l20_command_left.yaml` or
`l20_command_right.yaml`, and moves toward `safe_command` after a MANUS
watchdog timeout or software e-stop.

## Native-25 Contract

The MANUS converter reads `chain_type` and `joint_type`, never raw node IDs.
The active L20 runtime uses one fixed 25-point contract:

```text
0       wrist
1..4    thumb: CMC/MCP/IP/TIP
5..9    index: MCP/PIP/IP/DIP/TIP
10..14  middle: MCP/PIP/IP/DIP/TIP
15..19  ring: MCP/PIP/IP/DIP/TIP
20..24  pinky: MCP/PIP/IP/DIP/TIP
```

The four raw MANUS thumb nodes MCP/PIP/DIP/TIP are interpreted as the
calibrated L20 CMC/MCP/IP/TIP chain. Long-finger MANUS MCP/PIP/IP/DIP/TIP
targets the L20 metacarpals/proximal/middle/distal/tip links. L20 distal links
remain mechanically coupled by the URDF mimic declarations; the 25-point
contract does not create extra hardware joints.

Incomplete, duplicate, non-finite, or degenerate frames are dropped before
retargeting. The palm frame always uses wrist, index MCP, and middle MCP.

## MANUS Calibration

Calibration is a prerequisite, but the calibration UI is not part of either
motion launch. To generate the per-side `.mcal` files:

```bash
source tools/setup_xr_env.sh
./tools/run_calibration_ui.sh
```

Close the calibration UI before starting MuJoCo or hardware. The UI only
creates MANUS calibration files; it does not create L20 command YAML or
thumb-zero calibration data.

## Deliberately Removed From This Path

The active runtime no longer contains selectable legacy layouts, distal-mode
switches, thumb-zero calibration, MuJoCo byte/compare modes, Tianji static
transforms, or a second legacy hand controller path. The retained SDK adapter,
command mapper, rate limiter, L20 driver, both hands' URDF/configuration, and
MANUS calibration code are all consumed by the two launch commands above.
