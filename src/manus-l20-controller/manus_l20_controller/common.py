"""Small shared utilities used by the active controller nodes."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy


def get_default_qos() -> QoSProfile:
    """Default QoS profile (for real-time control)."""
    return QoSProfile(
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=1,
    )


def get_package_config_path(package_name: str, config_filename: str) -> Optional[Path]:
    """Resolve the path to a config file shipped inside a ROS2 package.

    Args:
        package_name: ROS2 package name.
        config_filename: config filename (under the package's config/ dir).

    Returns:
        Path to the config file, or None if the package cannot be located.
    """
    from ament_index_python.packages import (
        get_package_share_directory,
        PackageNotFoundError,
    )
    try:
        share_dir = Path(get_package_share_directory(package_name))
    except PackageNotFoundError:
        # Package not installed in the current AMENT_PREFIX_PATH — the
        # caller has to handle this (typically: fall back to a CLI-supplied
        # path). Any other ament error is a real install bug we want
        # propagated.
        return None
    return share_dir / "config" / config_filename
