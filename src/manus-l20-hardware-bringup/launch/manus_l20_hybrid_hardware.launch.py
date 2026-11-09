"""Launch hybrid MANUS L20 control with the L20 CAN driver."""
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
    haptics_share = FindPackageShare("manus_l20_haptics")
    manus_package_share = FindPackageShare("manus_ros2")
    manus_calibration_root = EnvironmentVariable(
        "MANUS_CALIBRATION_DIR",
        default_value=PathJoinSubstitution([manus_package_share, "calibration"]),
    )
    left_calibration_default = EnvironmentVariable(
        "MANUS_LEFT_CALIBRATION",
        default_value=PathJoinSubstitution([manus_calibration_root, "Calibration_left.mcal"]),
    )
    local_left_urdf = PathJoinSubstitution(
        [l20_description_share, "urdf", "linkerhand_L20v10.1_left.urdf"]
    )
    local_right_urdf = PathJoinSubstitution(
        [l20_description_share, "urdf", "linkerhand_L20v10.1_right.urdf"]
    )
    local_sdk_root = EnvironmentVariable("L20_SDK_ROOT", default_value="")
    # The driver receives the SDK layout directly.  This is the canonical
    # safe command with the control-layout thumb roll/yaw slots swapped.
    sdk_safe_command = [
        0, 255, 255, 255, 255, 255, 163, 129, 86, 62,
        128, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    ]

    side = LaunchConfiguration("side")
    enable_haptics = LaunchConfiguration("enable_haptics")

    def side_condition(requested: str) -> IfCondition:
        return IfCondition(
            PythonExpression([
                "'", side, "' == '", requested, "' or '", side, "' == 'both'"
            ])
        )

    def haptics_condition(requested: str) -> IfCondition:
        return IfCondition(
            PythonExpression([
                "('", side, "' == '", requested, "' or '", side,
                "' == 'both') and '", enable_haptics, "' == 'true'"
            ])
        )

    def choose_override(override_name: str, fallback_name: str) -> PythonExpression:
        return PythonExpression([
            "'", LaunchConfiguration(override_name), "' if '",
            LaunchConfiguration(override_name), "' else '",
            LaunchConfiguration(fallback_name), "'"
        ])

    def hardware_nodes(
        requested_side: str,
        retarget_filename: str,
        command_filename: str,
        command_topic: str,
        sdk_command_topic: str,
        safe_command: list[int],
        can_arg: str,
        tactile_can_arg: str,
        haptic_glove_id_arg: str,
    ) -> list[Node]:
        return [
            Node(
                package="manus_l20_controller",
                executable="manus_l20_controller",
                name=f"manus_l20_hybrid_{requested_side}",
                output="screen",
                emulate_tty=True,
                condition=side_condition(requested_side),
                additional_env={
                    "L20_LEFT_URDF": LaunchConfiguration("l20_left_urdf"),
                    "L20_RIGHT_URDF": LaunchConfiguration("l20_right_urdf"),
                    "PYTHONPATH": PythonExpression([
                        "'", LaunchConfiguration("pin_cmeel_prefix"),
                        "/lib/python3.10/site-packages:",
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
                    "--command-topic", command_topic,
                    "--manus-layout", LaunchConfiguration("manus_layout"),
                    "--control-rate", LaunchConfiguration("control_rate"),
                    "--command-limiter-enabled", LaunchConfiguration("command_limiter_enabled"),
                    "--debug-thumb-command", LaunchConfiguration("debug_thumb_command"),
                    "--force-control-enabled", LaunchConfiguration("enable_force_control"),
                ],
            ),
            Node(
                package="manus_l20_controller",
                executable="l20_sdk_command_adapter",
                name=f"l20_sdk_command_adapter_{requested_side}",
                output="screen",
                emulate_tty=True,
                condition=side_condition(requested_side),
                arguments=[
                    "--input-topic", command_topic,
                    "--output-topic", sdk_command_topic,
                    "--debug-thumb-command", LaunchConfiguration("debug_thumb_command"),
                ],
            ),
            Node(
                package="l20_driver",
                executable="driver_node",
                name=f"l20_driver_{requested_side}",
                output="screen",
                emulate_tty=True,
                condition=side_condition(requested_side),
                parameters=[{
                    "command_topic": sdk_command_topic,
                    "joint_states_topic": f"/l20/{requested_side}/joint_states",
                    "hand_side": requested_side,
                    "hand_joint": "L20",
                    "can": LaunchConfiguration(can_arg),
                    "sdk_root": LaunchConfiguration("l20_sdk_root"),
                    "enable_hardware": LaunchConfiguration("enable_l20_hardware"),
                    # The driver's e-stop bypasses the command adapter, so
                    # this local safe pose uses the SDK's swapped thumb layout.
                    "safe_command": safe_command,
                }],
            ),
            Node(
                package="manus_l20_haptics",
                executable="tactile_source_node",
                name=f"manus_l20_tactile_source_{requested_side}",
                output="screen",
                emulate_tty=True,
                condition=haptics_condition(requested_side),
                parameters=[
                    PathJoinSubstitution([haptics_share, "config", "tactile_source.yaml"]),
                    {
                        "hand_side": requested_side,
                        "hand_joint": LaunchConfiguration("tactile_hand_joint"),
                        "can": choose_override("tactile_can", tactile_can_arg),
                        "sdk_root": LaunchConfiguration("l20_sdk_root"),
                        "poll_rate_hz": LaunchConfiguration("tactile_rate_hz"),
                        "force_topic": f"/manus_l20_haptics/{requested_side}/force",
                        "read_mode": LaunchConfiguration("tactile_read_mode"),
                        "mock": LaunchConfiguration("tactile_mock"),
                        "matrix_reduce": LaunchConfiguration("tactile_matrix_reduce"),
                        "matrix_sleep_sec": LaunchConfiguration("tactile_matrix_sleep_sec"),
                    },
                ],
            ),
            Node(
                package="manus_l20_haptics",
                executable="haptic_feedback_node",
                name=f"manus_l20_haptic_feedback_{requested_side}",
                output="screen",
                emulate_tty=True,
                condition=haptics_condition(requested_side),
                parameters=[
                    PathJoinSubstitution([haptics_share, "config", "haptic_feedback.yaml"]),
                    {
                        "glove_id": choose_override("haptic_glove_id", haptic_glove_id_arg),
                        "force_topic": f"/manus_l20_haptics/{requested_side}/force",
                        "vib_topic": LaunchConfiguration("haptic_vib_topic"),
                        "normal_force_full_scale": LaunchConfiguration("haptic_normal_force_full_scale"),
                        "approach_full_scale": LaunchConfiguration("haptic_approach_full_scale"),
                        "attack_alpha": LaunchConfiguration("haptic_attack_alpha"),
                        "release_alpha": LaunchConfiguration("haptic_release_alpha"),
                        "contact_threshold": LaunchConfiguration("haptic_contact_threshold"),
                        "contact_min_intensity": LaunchConfiguration("haptic_contact_min_intensity"),
                        "use_approach": LaunchConfiguration("haptic_use_approach"),
                        "max_intensity": LaunchConfiguration("haptic_max_intensity"),
                        "invert_fingers": LaunchConfiguration("haptic_invert_fingers"),
                    },
                ],
            ),
        ]

    return LaunchDescription([
        DeclareLaunchArgument(
            "side",
            default_value="left",
            choices=("left", "right", "both"),
            description="Start the left hand, right hand, or both hand control paths.",
        ),
        # Hardware stays opt-in even though this launch includes the driver.
        DeclareLaunchArgument("enable_l20_hardware", default_value="false"),
        DeclareLaunchArgument("enable_haptics", default_value="false"),
        DeclareLaunchArgument(
            "enable_force_control",
            default_value="false",
            description="Enable tactile per-finger force/admittance control.",
        ),
        DeclareLaunchArgument("l20_can", default_value="can0"),
        DeclareLaunchArgument(
            "l20_left_can",
            default_value=LaunchConfiguration("l20_can"),
            description="CAN interface for the left L20; defaults to l20_can.",
        ),
        DeclareLaunchArgument(
            "l20_right_can",
            default_value=LaunchConfiguration("l20_can"),
            description="CAN interface for the right L20; defaults to l20_can.",
        ),
        DeclareLaunchArgument(
            "tactile_can",
            default_value="",
            description="Optional CAN override for tactile queries; otherwise follows each L20 CAN.",
        ),
        DeclareLaunchArgument(
            "tactile_left_can",
            default_value=LaunchConfiguration("l20_left_can"),
            description="CAN interface for the left tactile reader.",
        ),
        DeclareLaunchArgument(
            "tactile_right_can",
            default_value=LaunchConfiguration("l20_right_can"),
            description="CAN interface for the right tactile reader.",
        ),
        DeclareLaunchArgument(
            "tactile_hand_joint",
            default_value="L20",
            description="SDK protocol used for L20 tactile queries.",
        ),
        DeclareLaunchArgument("tactile_rate_hz", default_value="20.0"),
        DeclareLaunchArgument("tactile_read_mode", default_value="auto"),
        DeclareLaunchArgument("tactile_mock", default_value="false"),
        DeclareLaunchArgument("tactile_matrix_reduce", default_value="max"),
        DeclareLaunchArgument("tactile_matrix_sleep_sec", default_value="0.005"),
        DeclareLaunchArgument(
            "haptic_glove_id",
            default_value="",
            description="Optional MANUS glove topic index override. Default follows current topic assignment: left=1, right=0.",
        ),
        DeclareLaunchArgument("haptic_left_glove_id", default_value="1"),
        DeclareLaunchArgument("haptic_right_glove_id", default_value="0"),
        DeclareLaunchArgument("haptic_vib_topic", default_value=""),
        DeclareLaunchArgument("haptic_normal_force_full_scale", default_value="100.0"),
        DeclareLaunchArgument("haptic_approach_full_scale", default_value="200.0"),
        DeclareLaunchArgument("haptic_attack_alpha", default_value="1.0"),
        DeclareLaunchArgument("haptic_release_alpha", default_value="1.0"),
        DeclareLaunchArgument("haptic_contact_threshold", default_value="0.0"),
        DeclareLaunchArgument("haptic_contact_min_intensity", default_value="0.10"),
        DeclareLaunchArgument("haptic_use_approach", default_value="false"),
        DeclareLaunchArgument("haptic_max_intensity", default_value="1.0"),
        DeclareLaunchArgument("haptic_invert_fingers", default_value="false"),
        DeclareLaunchArgument("control_rate", default_value="60.0"),
        DeclareLaunchArgument(
            "command_limiter_enabled",
            default_value="true",
            description="Keep command safety bounds and per-cycle slew limiting enabled.",
        ),
        DeclareLaunchArgument(
            "manus_layout",
            default_value="l20_native_25",
            choices=("l20_native_25",),
        ),
        DeclareLaunchArgument("debug_thumb_command", default_value="false"),
        DeclareLaunchArgument("l20_sdk_root", default_value=local_sdk_root),
        DeclareLaunchArgument("l20_left_urdf", default_value=EnvironmentVariable("L20_LEFT_URDF", default_value=local_left_urdf)),
        DeclareLaunchArgument("l20_right_urdf", default_value=EnvironmentVariable("L20_RIGHT_URDF", default_value=local_right_urdf)),
        DeclareLaunchArgument("left_calibration_path", default_value=left_calibration_default),
        DeclareLaunchArgument(
            "right_calibration_path",
            default_value=EnvironmentVariable(
                "MANUS_RIGHT_CALIBRATION",
                default_value=PathJoinSubstitution([manus_calibration_root, "Calibration_right.mcal"]),
            ),
        ),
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
        *hardware_nodes(
            "left",
            "retarget_manus_l20_left.yaml",
            "l20_command_left.yaml",
            "/l20/left/command",
            "/l20/left/sdk_command",
            sdk_safe_command,
            "l20_left_can",
            "tactile_left_can",
            "haptic_left_glove_id",
        ),
        *hardware_nodes(
            "right",
            "retarget_manus_l20_right.yaml",
            "l20_command_right.yaml",
            "/l20/right/command",
            "/l20/right/sdk_command",
            sdk_safe_command,
            "l20_right_can",
            "tactile_right_can",
            "haptic_right_glove_id",
        ),
    ])
