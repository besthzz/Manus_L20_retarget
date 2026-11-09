"""Launch the hybrid MANUS L20 command path in MuJoCo, without a CAN driver."""
from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    controller_share = FindPackageShare("manus_l20_controller")
    l20_description_share = FindPackageShare("l20_description")
    manus_package_share = FindPackageShare("manus_ros2")
    manus_calibration_root = EnvironmentVariable(
        "MANUS_CALIBRATION_DIR",
        default_value=PathJoinSubstitution([manus_package_share, "calibration"]),
    )
    left_calibration_default = EnvironmentVariable(
        "MANUS_LEFT_CALIBRATION",
        default_value=PathJoinSubstitution([manus_calibration_root, "Calibration_left.mcal"]),
    )
    right_calibration_default = EnvironmentVariable(
        "MANUS_RIGHT_CALIBRATION",
        default_value=PathJoinSubstitution([manus_calibration_root, "Calibration_right.mcal"]),
    )
    local_left_urdf = PathJoinSubstitution(
        [l20_description_share, "urdf", "linkerhand_L20v10.1_left.urdf"]
    )
    local_right_urdf = PathJoinSubstitution(
        [l20_description_share, "urdf", "linkerhand_L20v10.1_right.urdf"]
    )

    side = LaunchConfiguration("side")
    side_condition = lambda requested: IfCondition(
        PythonExpression([
            "'", side, "' == '", requested, "' or '", side, "' == 'both'"
        ])
    )

    def simulation_node(
        requested_side: str,
        urdf_arg: str,
        retarget_filename: str,
        command_filename: str,
        landmarks_topic: str,
    ) -> Node:
        return Node(
            package="manus_l20_controller",
            executable="manus_l20_mujoco_sim",
            name=f"manus_l20_hybrid_mujoco_{requested_side}",
            output="screen",
            emulate_tty=True,
            condition=side_condition(requested_side),
            additional_env={
                "L20_LEFT_URDF": LaunchConfiguration("l20_left_urdf"),
                "L20_RIGHT_URDF": LaunchConfiguration("l20_right_urdf"),
                "PYTHONPATH": PythonExpression([
                    "'", LaunchConfiguration("mujoco_pythonpath"), ":",
                    LaunchConfiguration("pin_cmeel_prefix"), "/lib/python3.10/site-packages:",
                    LaunchConfiguration("conda_retarget_site"), ":",
                    EnvironmentVariable("PYTHONPATH", default_value=""), "'",
                ]),
                "LD_LIBRARY_PATH": PythonExpression([
                    "'", LaunchConfiguration("pin_cmeel_prefix"), "/lib:",
                    EnvironmentVariable("LD_LIBRARY_PATH", default_value=""), "'",
                ]),
            },
            arguments=[
                "--side", requested_side,
                "--retarget-config",
                PathJoinSubstitution([controller_share, "config", retarget_filename]),
                "--command-config",
                PathJoinSubstitution([controller_share, "config", command_filename]),
                "--urdf", LaunchConfiguration(urdf_arg),
                "--landmarks-topic", landmarks_topic,
                "--frame", LaunchConfiguration("frame"),
                "--show-skeleton", LaunchConfiguration("show_skeleton"),
                "--manus-layout", LaunchConfiguration("manus_layout"),
                "--filter-alpha", LaunchConfiguration("filter_alpha"),
                "--thumb-sim-mode", LaunchConfiguration("thumb_sim_mode"),
            ],
        )

    return LaunchDescription([
        DeclareLaunchArgument(
            "side",
            default_value="left",
            choices=("left", "right", "both"),
            description="Start the left hand, right hand, or both hand simulations.",
        ),
        DeclareLaunchArgument("frame", default_value="body"),
        DeclareLaunchArgument(
            "show_skeleton",
            default_value="true",
            choices=("true", "false"),
            description="Show MANUS, retarget target, and robot FK skeleton overlays.",
        ),
        DeclareLaunchArgument(
            "manus_layout",
            default_value="l20_native_25",
            choices=("l20_native_25",),
        ),
        DeclareLaunchArgument("filter_alpha", default_value="1.0"),
        DeclareLaunchArgument("thumb_sim_mode", default_value="angles"),
        DeclareLaunchArgument(
            "l20_left_urdf",
            default_value=EnvironmentVariable("L20_LEFT_URDF", default_value=local_left_urdf),
        ),
        DeclareLaunchArgument(
            "l20_right_urdf",
            default_value=EnvironmentVariable("L20_RIGHT_URDF", default_value=local_right_urdf),
        ),
        DeclareLaunchArgument("left_calibration_path", default_value=left_calibration_default),
        DeclareLaunchArgument(
            "right_calibration_path",
            default_value=right_calibration_default,
        ),
        DeclareLaunchArgument("mujoco_pythonpath", default_value=EnvironmentVariable("MUJOCO_PYTHONPATH", default_value="")),
        DeclareLaunchArgument("pin_cmeel_prefix", default_value=EnvironmentVariable("PIN_CMEEL_PREFIX", default_value="")),
        DeclareLaunchArgument("conda_retarget_site", default_value=EnvironmentVariable("CONDA_RETARGET_SITE", default_value="")),
        Node(
            package="manus_ros2", executable="manus_data_publisher", name="manus_data_publisher",
            output="screen", emulate_tty=True,
            parameters=[
                {"load_calibration": True},
                {"left_calibration_path": LaunchConfiguration("left_calibration_path")},
                {"right_calibration_path": LaunchConfiguration("right_calibration_path")},
            ],
        ),
        simulation_node(
            "left",
            "l20_left_urdf",
            "retarget_manus_l20_left.yaml",
            "l20_command_left.yaml",
            "/manus/left/l20_25_landmarks",
        ),
        simulation_node(
            "right",
            "l20_right_urdf",
            "retarget_manus_l20_right.yaml",
            "l20_command_right.yaml",
            "/manus/right/l20_25_landmarks",
        ),
    ])
