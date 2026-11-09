#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$workspace_root"

# shellcheck disable=SC1091
set +u
source "$workspace_root/tools/setup_xr_env.sh"
set -u
colcon build --symlink-install "$@"
