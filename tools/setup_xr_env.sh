#!/usr/bin/env bash
set -eo pipefail

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "请使用 source tools/setup_xr_env.sh" >&2
  exit 2
fi

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "$workspace_root/.env" ]]; then
  set -a
  # .env is an optional, local shell-compatible configuration file.
  # shellcheck disable=SC1091
  source "$workspace_root/.env"
  set +a
fi

xr_prefix="${XR_CONDA_PREFIX:-$HOME/.conda/envs/xr}"

if [[ ! -x "$xr_prefix/bin/python" ]]; then
  echo "找不到 xr Python：$xr_prefix/bin/python" >&2
  echo "请先创建 Python 3.10 Conda/venv 环境，并安装 requirements-xr.txt 中的依赖。" >&2
  return 1
fi

if [[ -d "$xr_prefix/conda-meta" ]]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "xr 环境是 Conda 环境，但当前 shell 找不到 conda 命令。" >&2
    return 1
  fi
  eval "$(conda shell.bash hook)"
  conda activate "$xr_prefix"
elif [[ -f "$xr_prefix/bin/activate" ]]; then
  # A regular Python venv can provide the same runtime when Conda is not used.
  # shellcheck disable=SC1091
  source "$xr_prefix/bin/activate"
else
  echo "无法激活 xr 环境：既不是可用的 Conda 环境，也没有 bin/activate。" >&2
  return 1
fi

source /opt/ros/humble/setup.bash
if [[ -f "$workspace_root/install/setup.bash" &&
      -f "$workspace_root/install/manus_l20_retargeting/share/manus_l20_retargeting/package.sh" ]]; then
  source "$workspace_root/install/setup.bash"
fi

export XR_CONDA_PREFIX="$xr_prefix"
export CONDA_RETARGET_SITE="${CONDA_RETARGET_SITE:-$xr_prefix/lib/python3.10/site-packages}"
export PIN_CMEEL_PREFIX="${PIN_CMEEL_PREFIX:-$CONDA_RETARGET_SITE/cmeel.prefix}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PIN_CMEEL_PREFIX/lib/python3.10/site-packages:$CONDA_RETARGET_SITE:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PIN_CMEEL_PREFIX/lib:$PIN_CMEEL_PREFIX/lib64:$xr_prefix/lib:${LD_LIBRARY_PATH:-}"
export MUJOCO_PYTHONPATH="${MUJOCO_PYTHONPATH:-$CONDA_RETARGET_SITE}"
export MANUS_L20_ROOT="$workspace_root"
export L20_SDK_ROOT="${L20_SDK_ROOT:-$workspace_root/vendor/l20_sdk}"
export L20_LEFT_URDF="${L20_LEFT_URDF:-$workspace_root/src/l20_description/urdf/linkerhand_L20v10.1_left.urdf}"
export L20_RIGHT_URDF="${L20_RIGHT_URDF:-$workspace_root/src/l20_description/urdf/linkerhand_L20v10.1_right.urdf}"
export MANUS_CALIBRATION_DIR="${MANUS_CALIBRATION_DIR:-$workspace_root/src/input_devices/manus_input/manus_ros2/calibration}"
export MANUS_LEFT_CALIBRATION="${MANUS_LEFT_CALIBRATION:-$MANUS_CALIBRATION_DIR/Calibration_left.mcal}"
export MANUS_RIGHT_CALIBRATION="${MANUS_RIGHT_CALIBRATION:-$MANUS_CALIBRATION_DIR/Calibration_right.mcal}"

"$xr_prefix/bin/python" - <<'PY'
import importlib.util
import sys

required = ("numpy", "scipy", "mujoco", "nlopt", "pinocchio")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("xr 环境缺少依赖: " + ", ".join(missing))
for name in required:
    __import__(name)
print("xr runtime ready:", sys.executable)
if importlib.util.find_spec("manus_l20_retargeting") is None:
    print("注意：当前工作区还没有构建 manus_l20_retargeting，请先运行 colcon build。")
PY

echo "MANUS_L20_ROOT=$MANUS_L20_ROOT"
echo "L20_SDK_ROOT=$L20_SDK_ROOT"
echo "L20_LEFT_URDF=$L20_LEFT_URDF"
echo "L20_RIGHT_URDF=$L20_RIGHT_URDF"

# ROS Humble's CMake packages must be configured with the system Python. The
# runtime PYTHONPATH and conda PATH above are required by MANUS-L20 nodes, but
# they expose xr's Python to ament's build subprocess. Isolate both only for
# colcon; normal ROS/Python commands keep the xr runtime environment.
if [[ -x /usr/bin/colcon ]]; then
  colcon() {
    env -u LD_LIBRARY_PATH \
      PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages \
      PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
      /usr/bin/colcon "$@"
  }
fi
