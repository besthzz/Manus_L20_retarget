#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-sim}"
can_interface="can0"

case "$mode" in
  sim|hardware|haptics|all) ;;
  *)
    echo "用法: $0 [sim|hardware|haptics|all] [can-interface]" >&2
    exit 2
    ;;
esac

if [[ $# -ge 2 ]]; then
  can_interface="$2"
fi

errors=0
warnings=0

ok() { printf '[OK]   %s\n' "$1"; }
warn() { printf '[WARN] %s\n' "$1"; warnings=$((warnings + 1)); }
fail() { printf '[FAIL] %s\n' "$1"; errors=$((errors + 1)); }

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  fail "ROS 2 Humble 未找到: /opt/ros/humble/setup.bash"
else
  # shellcheck disable=SC1091
  set +u
  source /opt/ros/humble/setup.bash
  set -u
  ok "ROS 2 Humble"
fi

if [[ ! -f "$workspace_root/.env" ]]; then
  warn "未找到 .env，将使用项目默认路径；需要外部资产时请复制 .env.example"
fi

if [[ ! -f "$workspace_root/tools/setup_xr_env.sh" ]]; then
  fail "缺少运行环境脚本: tools/setup_xr_env.sh"
else
  set +u
  if source "$workspace_root/tools/setup_xr_env.sh" >/dev/null; then
    setup_ok=true
  else
    setup_ok=false
  fi
  set -u
  if [[ "$setup_ok" == true ]]; then
    ok "xr Python runtime"
  else
    fail "xr 运行环境初始化失败；请检查 Conda、requirements-xr.txt 和 ROS Humble"
  fi
fi

if [[ ! -f "$workspace_root/install/setup.bash" ]]; then
  fail "工作区尚未构建: install/setup.bash 不存在；请运行 colcon build --symlink-install"
else
  # shellcheck disable=SC1091
  set +u
  source "$workspace_root/install/setup.bash"
  set -u
  ok "ROS 工作区已构建"
fi

python_bin="${XR_CONDA_PREFIX:-}/bin/python"
if [[ -x "$python_bin" ]]; then
  if "$python_bin" - <<'PY'
import importlib.util
required = ("numpy", "scipy", "mujoco", "nlopt", "pinocchio", "yaml")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("missing: " + ", ".join(missing))
PY
  then
    ok "Python numerical and IK dependencies"
  else
    fail "xr 环境缺少 numpy/scipy/mujoco/nlopt/pinocchio/PyYAML 中的至少一个"
  fi
else
  fail "找不到 xr Python: ${python_bin:-<XR_CONDA_PREFIX>/bin/python}"
fi

check_file() {
  local path="$1"
  local label="$2"
  if [[ -f "$path" ]]; then
    ok "$label: $path"
  else
    fail "$label 不存在: $path"
  fi
}

check_dir() {
  local path="$1"
  local label="$2"
  if [[ -d "$path" ]]; then
    ok "$label: $path"
  else
    fail "$label 不存在: $path"
  fi
}

left_urdf="${L20_LEFT_URDF:-$workspace_root/src/l20_description/urdf/linkerhand_L20v10.1_left.urdf}"
right_urdf="${L20_RIGHT_URDF:-$workspace_root/src/l20_description/urdf/linkerhand_L20v10.1_right.urdf}"
if [[ "$mode" != haptics ]]; then
  check_file "$left_urdf" "左手 L20 URDF"
  if [[ "$mode" != sim ]]; then
    check_file "$right_urdf" "右手 L20 URDF"
  fi
fi

if [[ "$mode" == hardware || "$mode" == haptics || "$mode" == all ]]; then
  sdk_root="${L20_SDK_ROOT:-$workspace_root/vendor/l20_sdk}"
  check_file "$sdk_root/LinkerHand/linker_hand_api.py" "L20 SDK API"
  if command -v ros2 >/dev/null 2>&1 && ros2 pkg prefix l20_driver >/dev/null 2>&1; then
    ok "l20_driver ROS package"
  else
    fail "找不到已构建的 l20_driver ROS package"
  fi
fi

if [[ "$mode" == sim || "$mode" == hardware || "$mode" == all ]]; then
  manus_sdk="$workspace_root/src/input_devices/manus_input/manus_ros2/ManusSDK/lib/libManusSDK_Integrated.so"
  if [[ -f "$manus_sdk" ]]; then
    if ! command -v file >/dev/null 2>&1; then
      fail "缺少 file 命令，无法验证 MANUS SDK 二进制: $manus_sdk"
    elif LC_ALL=C file -Lb "$manus_sdk" | grep -q '^ELF '; then
      ok "MANUS SDK library"
    else
      fail "MANUS SDK library is not an ELF binary; restore the Git LFS object before building: $manus_sdk"
    fi
  else
    fail "MANUS SDK library 不存在: $manus_sdk"
  fi

  calibration_dir="${MANUS_CALIBRATION_DIR:-$workspace_root/src/input_devices/manus_input/manus_ros2/calibration}"
  left_calibration="${MANUS_LEFT_CALIBRATION:-$calibration_dir/Calibration_left.mcal}"
  right_calibration="${MANUS_RIGHT_CALIBRATION:-$calibration_dir/Calibration_right.mcal}"
  if [[ -f "$left_calibration" ]]; then
    ok "左手 MANUS calibration"
  else
    warn "左手 MANUS calibration 不存在: $left_calibration；请运行 tools/run_calibration_ui.sh"
  fi
  if [[ "$mode" != sim ]]; then
    if [[ -f "$right_calibration" ]]; then
      ok "右手 MANUS calibration"
    else
      warn "右手 MANUS calibration 不存在: $right_calibration；请运行 tools/run_calibration_ui.sh"
    fi
  fi
fi

if [[ "$mode" == hardware || "$mode" == all ]]; then
  if command -v ip >/dev/null 2>&1 && ip link show "$can_interface" >/dev/null 2>&1; then
    ok "CAN interface: $can_interface"
  else
    fail "找不到 CAN interface: $can_interface；请先配置 SocketCAN"
  fi
fi

if command -v ros2 >/dev/null 2>&1; then
  required_packages=(manus_l20_controller manus_l20_bringup manus_l20_retargeting)
  if [[ "$mode" == hardware || "$mode" == all ]]; then
    required_packages+=(l20_driver l20_description)
  fi
  if [[ "$mode" == haptics || "$mode" == hardware || "$mode" == all ]]; then
    required_packages+=(manus_l20_haptics_msgs manus_l20_haptics)
  fi
  for package in "${required_packages[@]}"; do
    if ros2 pkg prefix "$package" >/dev/null 2>&1; then
      ok "ROS package: $package"
    else
      fail "ROS package 未找到: $package"
    fi
  done
fi

printf '\n诊断结果: %d 个失败, %d 个提示\n' "$errors" "$warnings"
if [[ "$errors" -ne 0 ]]; then
  exit 1
fi
