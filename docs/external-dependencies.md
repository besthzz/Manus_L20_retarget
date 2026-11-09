# External Dependencies

This workspace contains the ROS 2 integration and retargeting code. Several
runtime assets are intentionally kept outside Git because they are vendor or
machine-specific files.

## System dependencies

- Ubuntu with ROS 2 Humble and `colcon`.
- Conda or a Python venv with Python 3.10 for the MANUS-L20 runtime.
- SocketCAN and a configured CAN interface for real L20 hardware.
- MANUS Core and a valid MANUS SDK license/dongle for glove input.

## Runtime assets

The following values can be set in `.env` using `.env.example` as a template:

| Variable | Purpose | Required for |
| --- | --- | --- |
| `XR_CONDA_PREFIX` | Conda environment or Python 3.10 venv | simulation and hardware |
| `L20_SDK_ROOT` | LinkerHand Python SDK | hardware and tactile feedback |
| `L20_LEFT_URDF` | Left L20 model | left simulation or hardware |
| `L20_RIGHT_URDF` | Right L20 model | right simulation or hardware |
| `MANUS_CALIBRATION_DIR` | Generated MANUS calibration directory | glove input |
| `MANUS_LEFT_CALIBRATION` | Left `.mcal` file override | left glove input |
| `MANUS_RIGHT_CALIBRATION` | Right `.mcal` file override | right glove input |

The default paths are derived from the checkout root when the corresponding
assets are present. The following paths are intentionally ignored by Git:

```text
vendor/l20_sdk/
src/l20_driver/
src/l20_description/urdf/*.urdf
src/l20_description/meshes/
```

Copy or provision the vendor assets before running `scripts/doctor.sh` for the
corresponding mode. The diagnostic script does not download, install, modify,
or delete any external asset.

## MANUS calibration

Operator-generated calibration files are not committed. Run the existing
calibration UI after the MANUS SDK and publisher have been built:

```bash
./tools/run_calibration_ui.sh
```

The UI writes the `.mcal` files to `MANUS_CALIBRATION_DIR` or the project
calibration directory by default.
