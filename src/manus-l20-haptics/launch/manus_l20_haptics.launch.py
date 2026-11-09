"""Run the L20 tactile reader and MANUS haptic mapper without motion control."""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("manus_l20_haptics")
    tactile_config = os.path.join(package_share, "config", "tactile_source.yaml")
    haptic_config = os.path.join(package_share, "config", "haptic_feedback.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("hand_side", default_value="left"),
        DeclareLaunchArgument("can", default_value="can0"),
        DeclareLaunchArgument("glove_id", default_value="1"),
        DeclareLaunchArgument("hand_joint", default_value="L20"),
        DeclareLaunchArgument("poll_rate_hz", default_value="10.0"),
        DeclareLaunchArgument("read_mode", default_value="auto"),
        DeclareLaunchArgument("mock", default_value="false"),
        DeclareLaunchArgument("force_topic", default_value="/manus_l20_haptics/force"),
        DeclareLaunchArgument("vib_topic", default_value=""),
        Node(
            package="manus_l20_haptics",
            executable="tactile_source_node",
            name="manus_l20_tactile_source",
            output="screen",
            parameters=[
                tactile_config,
                {
                    "hand_side": LaunchConfiguration("hand_side"),
                    "can": LaunchConfiguration("can"),
                    "hand_joint": LaunchConfiguration("hand_joint"),
                    "poll_rate_hz": LaunchConfiguration("poll_rate_hz"),
                    "read_mode": LaunchConfiguration("read_mode"),
                    "mock": LaunchConfiguration("mock"),
                    "force_topic": LaunchConfiguration("force_topic"),
                },
            ],
        ),
        Node(
            package="manus_l20_haptics",
            executable="haptic_feedback_node",
            name="manus_l20_haptic_feedback",
            output="screen",
            parameters=[
                haptic_config,
                {
                    "glove_id": LaunchConfiguration("glove_id"),
                    "force_topic": LaunchConfiguration("force_topic"),
                    "vib_topic": LaunchConfiguration("vib_topic"),
                },
            ],
        ),
    ])
