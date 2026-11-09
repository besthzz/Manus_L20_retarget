#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$workspace_root"

# shellcheck disable=SC1091
set +u
source "$workspace_root/tools/setup_xr_env.sh"
set -u
if [[ ! -f "$workspace_root/install/setup.bash" ]]; then
  echo "工作区尚未构建，请先运行: $workspace_root/scripts/build.sh" >&2
  exit 1
fi

set +u
source "$workspace_root/install/setup.bash"
set -u

test_paths=(
  src/manus-l20-controller/test
  src/manus-l20-retargeting/test
  src/manus-l20-haptics/test
)
if [[ $# -gt 0 ]]; then
  test_paths=("$@")
fi

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$XR_CONDA_PREFIX/bin/python" -m pytest -q "${test_paths[@]}"
