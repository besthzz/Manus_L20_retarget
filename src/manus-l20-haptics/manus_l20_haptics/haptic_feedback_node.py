from __future__ import annotations

import rclpy
from rclpy.node import Node

from manus_l20_haptics_msgs.msg import FingerForce
from manus_ros2_msgs.msg import ManusVibrationCommand

from .haptic_mapper import HapticMapper, HapticMappingConfig


class HapticFeedbackNode(Node):
    """Map L20 fingertip forces to MANUS vibration motor commands."""

    def __init__(self) -> None:
        super().__init__("manus_l20_haptic_feedback")

        self.declare_parameter("glove_id", 0)
        self.declare_parameter("force_topic", "/manus_l20_haptics/force")
        self.declare_parameter("vib_topic", "")
        self.declare_parameter("normal_force_full_scale", 100.0)
        self.declare_parameter("approach_full_scale", 200.0)
        self.declare_parameter("attack_alpha", 1.0)
        self.declare_parameter("release_alpha", 1.0)
        self.declare_parameter("contact_threshold", 0.0)
        self.declare_parameter("contact_min_intensity", 0.10)
        self.declare_parameter("use_approach", False)
        self.declare_parameter("max_intensity", 1.0)
        self.declare_parameter("invert_fingers", False)

        glove_id = int(self.get_parameter("glove_id").value)
        force_topic = str(self.get_parameter("force_topic").value)
        vib_topic = str(self.get_parameter("vib_topic").value).strip()
        if not vib_topic:
            vib_topic = f"/manus_glove_{glove_id}/vibration_cmd"

        self._mapper = HapticMapper(
            HapticMappingConfig(
                normal_force_full_scale=float(
                    self.get_parameter("normal_force_full_scale").value
                ),
                approach_full_scale=float(self.get_parameter("approach_full_scale").value),
                attack_alpha=float(self.get_parameter("attack_alpha").value),
                release_alpha=float(self.get_parameter("release_alpha").value),
                contact_threshold=float(self.get_parameter("contact_threshold").value),
                contact_min_intensity=float(
                    self.get_parameter("contact_min_intensity").value
                ),
                use_approach=bool(self.get_parameter("use_approach").value),
                max_intensity=float(self.get_parameter("max_intensity").value),
                invert_fingers=bool(self.get_parameter("invert_fingers").value),
            )
        )
        self._pub = self.create_publisher(ManusVibrationCommand, vib_topic, 10)
        self._sub = self.create_subscription(FingerForce, force_topic, self._on_force, 10)
        self.get_logger().info(
            f"Haptic feedback ready: {force_topic} -> {vib_topic} "
            f"(glove_id={glove_id}, full_scale="
            f"{self._mapper.config.normal_force_full_scale:.1f})"
        )

    def _on_force(self, msg: FingerForce) -> None:
        intensities = self._mapper.update(msg.normal_force, msg.approach_increment)
        command = ManusVibrationCommand()
        command.intensities = intensities
        self._pub.publish(command)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HapticFeedbackNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
