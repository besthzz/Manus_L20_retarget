"""ROS adapter for the installed L20 SDK's thumb roll/yaw byte layout."""
from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from std_msgs.msg import UInt8MultiArray

from .common import get_default_qos
from .l20_sdk_layout import sdk_command_from_control_command


class L20SdkCommandAdapter(Node):
    def __init__(self, input_topic: str, output_topic: str, debug_thumb_command: bool) -> None:
        super().__init__("l20_sdk_command_adapter")
        self._debug_thumb_command = debug_thumb_command
        self._last_debug_time = 0.0
        qos = get_default_qos()
        self._publisher = self.create_publisher(UInt8MultiArray, output_topic, qos)
        self.create_subscription(UInt8MultiArray, input_topic, self._on_command, qos)

    def _on_command(self, message: UInt8MultiArray) -> None:
        try:
            command = sdk_command_from_control_command(np.asarray(message.data, dtype=np.uint8))
        except ValueError as exc:
            self.get_logger().warn(f"ignored invalid L20 command: {exc}")
            return
        output = UInt8MultiArray()
        output.data = [int(value) for value in command]
        self._publisher.publish(output)
        self._log_thumb_command(command)

    def _log_thumb_command(self, sdk_command: np.ndarray) -> None:
        if not self._debug_thumb_command:
            return
        now = time.monotonic()
        if now - self._last_debug_time < 0.2:
            return
        self._last_debug_time = now
        self.get_logger().info(
            "L20 SDK bytes [0=pitch,10=roll,5=yaw,15=mcp]: "
            f"{int(sdk_command[0])}, {int(sdk_command[10])}, "
            f"{int(sdk_command[5])}, {int(sdk_command[15])}"
        )


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adapt canonical L20 commands for the installed SDK")
    parser.add_argument("--input-topic", required=True)
    parser.add_argument("--output-topic", required=True)
    parser.add_argument("--debug-thumb-command", default="false")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    program_name = sys.argv[0] if sys.argv else "l20_sdk_command_adapter"
    raw_argv = sys.argv if argv is None else [program_name, *argv]
    args = _parse_args(remove_ros_args(raw_argv)[1:])
    rclpy.init(args=raw_argv)
    node = L20SdkCommandAdapter(
        args.input_topic,
        args.output_topic,
        _parse_bool(args.debug_thumb_command),
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _parse_bool(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"--debug-thumb-command must be true or false, got {value!r}")


if __name__ == "__main__":  # pragma: no cover
    main()
