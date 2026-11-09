#!/usr/bin/env bash
# Start the MANUS SDK glove-calibration workbench from this workspace.
set -euo pipefail

workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ui_script="$workspace_root/tools/manus_calibration_ui.py"
bridge_script="$workspace_root/tools/manus_calibration_ros_bridge.py"
publisher_source="$workspace_root/src/input_devices/manus_input/manus_ros2"
message_source="$workspace_root/src/input_devices/manus_input/manus_ros2_msgs"
sdk_source="$publisher_source/ManusSDK"
publisher_binary="$workspace_root/install/manus_ros2/lib/manus_ros2/manus_data_publisher"
calibration_dir="${MANUS_CALIBRATION_DIR:-$publisher_source/calibration}"

for required_path in "$ui_script" "$bridge_script" "$publisher_source" "$message_source" "$sdk_source"; do
  if [[ ! -e "$required_path" ]]; then
    echo "MANUS calibration file not found: $required_path" >&2
    exit 1
  fi
done

if [[ ! -f "$sdk_source/lib/libManusSDK_Integrated.so" ]]; then
  echo "MANUS Integrated SDK library not found: $sdk_source/lib/libManusSDK_Integrated.so" >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
if [[ -f "$workspace_root/install/setup.bash" ]]; then
  source "$workspace_root/install/setup.bash"
fi
set -u

needs_build=false
if [[ ! -x "$publisher_binary" ]]; then
  needs_build=true
else
  # install/ uses a symlink to the colcon build artifact. Compare source
  # timestamps with the real binary; the symlink's own mtime is not updated
  # by every rebuild and would otherwise trigger a build on every launch.
  publisher_binary_real="$(readlink -f "$publisher_binary")"
  if [[ ! -x "$publisher_binary_real" ]] ||
     find "$publisher_source/src" "$message_source/msg" "$publisher_source/CMakeLists.txt" \
       "$message_source/CMakeLists.txt" -type f -newer "$publisher_binary_real" -print -quit | grep -q .; then
    needs_build=true
  fi
fi

if [[ "$needs_build" == true ]]; then
  if [[ "${MANUS_CALIBRATION_AUTO_BUILD:-0}" == "1" ]]; then
    echo "MANUS publisher is missing or older than its source; building it now."
    colcon build \
      --packages-select manus_ros2_msgs manus_ros2 \
      --symlink-install \
      --cmake-args \
      -DPython3_EXECUTABLE=/usr/bin/python3.10 \
      -DPYTHON_EXECUTABLE=/usr/bin/python3.10
    set +u
    source "$workspace_root/install/setup.bash"
    set -u
  else
    echo "MANUS publisher is missing or older than its source: $publisher_binary" >&2
    echo "Build first with: colcon build --packages-select manus_ros2_msgs manus_ros2 --symlink-install" >&2
    echo "Or allow this launcher to build it with MANUS_CALIBRATION_AUTO_BUILD=1." >&2
    exit 1
  fi
fi

if [[ ! -x "$publisher_binary" ]]; then
  echo "MANUS publisher was not built: $publisher_binary" >&2
  exit 1
fi

mkdir -p "$calibration_dir"
export PYTHONPATH="/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$workspace_root/install/manus_ros2/lib/manus_ros2:$sdk_source/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ "${QT_QPA_PLATFORM:-}" == "wayland" ]]; then
  # The system PyQt5 installation on this machine ships xcb but no Wayland
  # platform plugin. Without this fallback Qt aborts before showing a window.
  echo "Qt Wayland plugin unavailable; using xcb platform." >&2
  unset QT_QPA_PLATFORM
fi
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"

publisher_pid=""
cleanup() {
  if [[ -n "$publisher_pid" ]] && kill -0 "$publisher_pid" 2>/dev/null; then
    kill -INT "$publisher_pid" 2>/dev/null || true
    wait "$publisher_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

publisher_is_running() {
  pgrep -f '/manus_ros2/manus_data_publisher([[:space:]]|$)' >/dev/null 2>&1 ||
    timeout 2s ros2 node list --no-daemon 2>/dev/null | grep -Eq '(^|/)manus_data_publisher$'
}

if publisher_is_running; then
  echo "An existing MANUS publisher is already running." >&2
  echo "Stop it with Ctrl+C before starting the calibration UI." >&2
  exit 1
fi

echo "Starting workspace MANUS publisher..."
"$publisher_binary" --ros-args \
  -p "load_calibration:=${MANUS_CALIBRATION_LOAD_EXISTING:-false}" \
  -p "calibration_output_dir:=$calibration_dir" &
publisher_pid=$!
sleep 0.5
if ! kill -0 "$publisher_pid" 2>/dev/null; then
  wait "$publisher_pid" || true
  publisher_pid=""
  echo "MANUS publisher failed to start; check MANUS Core, Dongle, and USB permissions." >&2
  exit 1
fi

calibration_topic_ready=false
for _ in {1..30}; do
  if timeout 2s ros2 topic list --no-daemon 2>/dev/null | grep -Fxq '/manus/calibration/command'; then
    calibration_topic_ready=true
    break
  fi
  sleep 0.5
done
if [[ "$calibration_topic_ready" != true ]]; then
  echo "The running MANUS publisher does not provide the Qt glove-calibration interface." >&2
  echo "Stop any old MANUS publisher and run this launcher again." >&2
  exit 1
fi

echo "Starting Qt MANUS glove calibration: $ui_script"
echo "MANUS .mcal output: $calibration_dir"
/usr/bin/python3 "$ui_script" "$@"
