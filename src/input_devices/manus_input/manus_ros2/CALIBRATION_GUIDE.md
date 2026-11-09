# MANUS Calibration

Calibration is performed by the workspace UI, not by a separate L20
calibration node. From the repository root:

```bash
source tools/setup_xr_env.sh
colcon build --packages-select manus_ros2_msgs manus_ros2 --symlink-install
source install/setup.bash
./tools/run_calibration_ui.sh
```

The UI starts the workspace `manus_data_publisher`, sends calibration commands
through `/manus/calibration/command`, and writes per-side `.mcal` files to
`MANUS_CALIBRATION_DIR` (or the package calibration directory by default).
Existing calibration files are not loaded unless
`MANUS_CALIBRATION_LOAD_EXISTING=true` is set.

The motion launch files load these files automatically and do not require a
separate calibration process at runtime. Close the calibration UI before
starting MuJoCo or hardware.
