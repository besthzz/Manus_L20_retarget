from __future__ import annotations

import importlib.util
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import rclpy
from rclpy.node import Node

from manus_l20_haptics_msgs.msg import FingerForce


def _load_api_class(sdk_root: Path):
    module_path = sdk_root.expanduser().resolve() / "LinkerHand" / "linker_hand_api.py"
    if not module_path.exists():
        raise FileNotFoundError(f"LinkerHand API module not found: {module_path}")
    linkerhand_root = str(module_path.parent)
    if linkerhand_root not in sys.path:
        sys.path.insert(0, linkerhand_root)
    spec = importlib.util.spec_from_file_location("manus_l20_haptics_linkerhand_api", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load LinkerHand API module from: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module.LinkerHandApi


class TactileSourceNode(Node):
    """Poll the L20 tactile protocol exposed by the LinkerHand SDK."""

    def __init__(self) -> None:
        super().__init__("manus_l20_tactile_source")

        self.declare_parameter("enabled", True)
        self.declare_parameter("mock", False)
        self.declare_parameter("hand_joint", "L20")
        self.declare_parameter("hand_side", "left")
        self.declare_parameter("can", "can0")
        self.declare_parameter("sdk_root", "")
        self.declare_parameter("poll_rate_hz", 10.0)
        self.declare_parameter("force_topic", "/manus_l20_haptics/force")
        self.declare_parameter("warn_poll_ms", 80.0)
        self.declare_parameter("read_mode", "auto")
        self.declare_parameter("matrix_reduce", "max")
        self.declare_parameter("matrix_sleep_sec", 0.009)

        self._enabled = bool(self.get_parameter("enabled").value)
        self._mock = bool(self.get_parameter("mock").value)
        self._rate = max(1.0, float(self.get_parameter("poll_rate_hz").value))
        self._warn_poll_ms = max(0.0, float(self.get_parameter("warn_poll_ms").value))
        self._read_mode = str(self.get_parameter("read_mode").value).lower()
        self._matrix_reduce = str(self.get_parameter("matrix_reduce").value).lower()
        self._matrix_sleep_sec = max(0.0, float(self.get_parameter("matrix_sleep_sec").value))
        self._hand_side = str(self.get_parameter("hand_side").value).lower()
        self._pub = self.create_publisher(
            FingerForce,
            str(self.get_parameter("force_topic").value),
            10,
        )
        self._hand: Any | None = None
        self._hand_lock = threading.RLock()
        self._init_thread: threading.Thread | None = None
        self._last_error: str | None = None
        self._touch_type = -1
        self._timer = self.create_timer(1.0 / self._rate, self._tick)

        if not self._enabled:
            self.get_logger().warn("L20 tactile source disabled by parameter")
        elif self._mock:
            self.get_logger().info("L20 tactile source running in mock mode")
        else:
            self._init_thread = threading.Thread(target=self._init_hand, daemon=True)
            self._init_thread.start()

    def _init_hand(self) -> None:
        sdk_root_value = str(self.get_parameter("sdk_root").value).strip()
        if not sdk_root_value:
            sdk_root_value = os.environ.get("L20_SDK_ROOT", "")
        if not sdk_root_value:
            sdk_root_value = str(Path(__file__).resolve().parents[3] / "vendor" / "l20_sdk")

        try:
            api_cls = _load_api_class(Path(sdk_root_value))
            hand_joint = str(self.get_parameter("hand_joint").value)
            can_channel = str(self.get_parameter("can").value)
            self.get_logger().info(
                f"Initializing tactile reader: hand_joint={hand_joint} "
                f"hand_side={self._hand_side} can={can_channel} sdk_root={sdk_root_value}"
            )
            hand = api_cls(
                hand_type=self._hand_side,
                hand_joint=hand_joint,
                can=can_channel,
            )
            with self._hand_lock:
                self._hand = hand
            self._touch_type = self._detect_touch_type(hand)
            if self._read_mode == "auto":
                # Matrix sensors expose a richer tactile frame.  Standard
                # L20 force sensors use the four scalar force queries.
                self._read_mode = "matrix" if self._touch_type > 1 else "force"
            elif self._touch_type > 1 and self._read_mode in {"force", "touch"}:
                # A matrix sensor does not provide a useful scalar normal
                # force response on the 0x20 query.  Keep the node usable
                # when an old launch command explicitly passes force/touch.
                self.get_logger().warn(
                    f"Detected matrix tactile sensor (touch_type={self._touch_type}), "
                    f"overriding read_mode={self._read_mode} with matrix"
                )
                self._read_mode = "matrix"
            self.get_logger().info(
                f"Tactile reader ready at {self._rate:.1f} Hz "
                f"(touch_type={self._touch_type}, read_mode={self._read_mode})"
            )
        except (Exception, SystemExit) as exc:
            self._last_error = repr(exc)
            self.get_logger().error(
                f"Tactile reader initialization failed: {exc!r}. "
                "Check CAN, SDK path, and hand_joint=L20."
            )

    @staticmethod
    def _detect_touch_type(hand: Any) -> int:
        try:
            return int(hand.get_touch_type())
        except Exception:
            return -1

    def _tick(self) -> None:
        if not self._enabled:
            return
        if self._mock:
            self._publish_mock()
            return
        with self._hand_lock:
            hand = self._hand
        if hand is None:
            return

        started = time.monotonic()
        try:
            data = self._read_tactile(hand)
            self._pub.publish(self._force_message(data))
            elapsed_ms = (time.monotonic() - started) * 1000.0
            if self._warn_poll_ms and elapsed_ms > self._warn_poll_ms:
                self.get_logger().warn(f"tactile read took {elapsed_ms:.1f} ms")
        except Exception as exc:
            message = repr(exc)
            if message != self._last_error:
                self.get_logger().error(f"tactile read failed: {exc!r}")
                self._last_error = message

    def _publish_mock(self) -> None:
        phase = time.monotonic() * 2.0 * math.pi * 0.35
        wave = 0.5 + 0.5 * math.sin(phase)
        normal = [wave * scale * 100.0 for scale in (1.0, 0.9, 0.95, 0.85, 0.75)]
        self._pub.publish(
            self._force_message(
                [normal, [value * 0.2 for value in normal], [0.0] * 5, normal]
            )
        )

    def _read_tactile(self, hand: Any) -> list[list[float]]:
        if self._read_mode == "matrix":
            normal = self._read_matrix_force(hand)
            return [normal, [0.0] * 5, [0.0] * 5, normal]
        if self._read_mode == "touch":
            touch = self._array5(hand.get_touch())
            normal = [100.0 if value > 0.0 else 0.0 for value in touch]
            return [normal, [0.0] * 5, [0.0] * 5, normal]
        return self._read_force(hand)

    @classmethod
    def _read_force(cls, hand: Any) -> list[list[float]]:
        """Read force frames from SDK methods that may only update a cache.

        The L20 SDK's query methods send a CAN request and update attributes
        such as ``normal_force``; unlike the G20 implementation, they return
        ``None``.  Prefer a method result when present, then fall back to the
        corresponding cache so both SDK variants remain readable.
        """
        low_level_hand = getattr(hand, "hand", hand)
        normal = cls._query_force_value(
            low_level_hand, "get_normal_force", "normal_force"
        )
        tangential = cls._query_force_value(
            low_level_hand, "get_tangential_force", "tangential_force"
        )
        direction = cls._query_force_value(
            low_level_hand, "get_tangential_force_dir", "tangential_force_dir"
        )
        approach_reader = getattr(low_level_hand, "get_approach_sensing", None)
        approach_name = "approach_sensing"
        if approach_reader is None:
            approach_reader = getattr(low_level_hand, "get_approach_inc")
            approach_name = "approach_inc"
        approach = cls._query_force_value(low_level_hand, approach_reader, approach_name)
        return [
            cls._array5(normal),
            cls._array5(tangential),
            cls._array5(direction),
            cls._array5(approach),
        ]

    @staticmethod
    def _query_force_value(hand: Any, reader: Any, cache_name: str) -> Any:
        """Run a force query and use its cache when the method returns None."""
        if isinstance(reader, str):
            reader = getattr(hand, reader)
        result = reader()
        return result if result is not None else getattr(hand, cache_name, None)

    def _read_matrix_force(self, hand: Any) -> list[float]:
        readers = (
            hand.get_thumb_matrix_touch,
            hand.get_index_matrix_touch,
            hand.get_middle_matrix_touch,
            hand.get_ring_matrix_touch,
            hand.get_little_matrix_touch,
        )
        result = []
        for reader in readers:
            try:
                matrix = reader(sleep_time=self._matrix_sleep_sec)
            except TypeError:
                matrix = reader()
            result.append(self._reduce_matrix(matrix))
        return result

    def _reduce_matrix(self, matrix: Any) -> float:
        values: list[float] = []
        try:
            for row in matrix:
                try:
                    values.extend(float(value) for value in row)
                except TypeError:
                    values.append(float(row))
        except TypeError:
            return 0.0
        values = [value for value in values if math.isfinite(value) and value >= 0.0]
        if not values:
            return 0.0
        if self._matrix_reduce == "sum":
            return sum(values)
        if self._matrix_reduce == "mean":
            return sum(values) / len(values)
        return max(values)

    def _force_message(self, data: Any) -> FingerForce:
        arrays = self._four_arrays(data)
        msg = FingerForce()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.hand_side = self._hand_side
        msg.normal_force = arrays[0]
        msg.tangential_force = arrays[1]
        msg.tangential_force_direction = arrays[2]
        msg.approach_increment = arrays[3]
        msg.sensor_mode = self._read_mode
        msg.valid = any(value >= 0.0 and math.isfinite(value) for value in arrays[0])
        return msg

    @staticmethod
    def _four_arrays(data: Any) -> list[list[float]]:
        arrays = data if isinstance(data, (list, tuple)) else []
        return [
            TactileSourceNode._array5(
                arrays[index] if len(arrays) > index else [], default=-1.0
            )
            for index in range(4)
        ]

    @staticmethod
    def _array5(values: Any, *, default: float = 0.0) -> list[float]:
        try:
            output = [float(value) for value in values]
        except (TypeError, ValueError):
            output = []
        if len(output) < 5:
            output.extend([default] * (5 - len(output)))
        return output[:5]

    def destroy_node(self) -> bool:
        with self._hand_lock:
            hand = self._hand
            self._hand = None
        if hand is not None:
            # The motion driver may share this interface.  Do not call the
            # SDK's close_can(), which also brings the system CAN link down.
            low_level_hand = getattr(hand, "hand", hand)
            bus = getattr(low_level_hand, "bus", None)
            shutdown_bus = getattr(bus, "shutdown", None)
            if callable(shutdown_bus):
                try:
                    shutdown_bus()
                except Exception as exc:
                    self.get_logger().warn(f"failed to close tactile CAN socket: {exc!r}")
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TactileSourceNode()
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
