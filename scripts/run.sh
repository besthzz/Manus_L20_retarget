#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$mode" in
  sim)
    launch_file="manus_l20_hybrid_mujoco.launch.py"
    ;;
  hardware)
    launch_package="manus_l20_hardware_bringup"
    launch_file="manus_l20_hybrid_hardware.launch.py"
    ;;
  haptics)
    launch_package="manus_l20_haptics"
    launch_file="manus_l20_haptics.launch.py"
    ;;
  *)
    echo "用法: $0 sim|hardware|haptics [ros2 launch 参数...]" >&2
    echo "示例: $0 sim side:=left manus_layout:=l20_native_25" >&2
    exit 2
    ;;
esac

if [[ $# -eq 0 ]]; then
  echo "请提供 launch 参数，例如 side:=left" >&2
  exit 2
fi

set +u
# shellcheck disable=SC1091
source "$workspace_root/tools/setup_xr_env.sh"
if [[ ! -f "$workspace_root/install/setup.bash" ]]; then
  echo "工作区尚未构建，请先运行: $workspace_root/scripts/build.sh" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$workspace_root/install/setup.bash"
set -u

exec ros2 launch "${launch_package:-manus_l20_bringup}" "$launch_file" "$@"
