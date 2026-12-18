#!/usr/bin/env python3
"""
joy_udp_bridge -- publish sensor_msgs/Joy from gamepad state streamed over UDP
by tools/joy_bridge_mac.py on the macOS host.

Stands in for joy_node in the sim, because OrbStack cannot pass the Mac's
gamepad through to the VM. The Joy message uses the SAME layout joy_node
(joy_linux / xpad) produced, so the teleop_twist_joy parameters and the
waypoint controller's `teleop_enable_button` in the bringup files work
unchanged:

    axes    0 left stick X   (left  = +1)    buttons 0 A      6 Back
            1 left stick Y   (up    = +1)            1 B      7 Start
            2 left trigger   (+1 released, -1 full)  2 X      8 Guide
            3 right stick X  (left  = +1)            3 Y      9 left stick click
            4 right stick Y  (up    = +1)            4 LB    10 right stick click
            5 right trigger  (+1 released, -1 full)  5 RB
            6 d-pad X        (left  = +1)
            7 d-pad Y        (up    = +1)

Safety: if no packet arrives for `timeout_sec`, the node publishes ONE neutral
message (all sticks centred, every button released, so the deadman drops and
teleop_twist_joy sends its zero twist) and then goes silent, which the
waypoint controller's joy_timeout_sec also reads as "deadman released".
"""
import json
import socket

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy

NUM_AXES = 8
NUM_BUTTONS = 11
BUTTON_ORDER = ["a", "b", "x", "y", "lb", "rb", "back", "start", "guide", "ls", "rs"]


class JoyUdpBridge(Node):
    def __init__(self):
        super().__init__("joy_udp_bridge")
        self.declare_parameter("bind_address", "0.0.0.0")
        self.declare_parameter("port", 9876)
        self.declare_parameter("deadzone", 0.05)
        self.declare_parameter("timeout_sec", 0.5)
        self.declare_parameter("frame_id", "joy")

        self.deadzone = float(self.get_parameter("deadzone").value)
        self.timeout = float(self.get_parameter("timeout_sec").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        bind = (str(self.get_parameter("bind_address").value),
                int(self.get_parameter("port").value))

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(bind)
        self.sock.setblocking(False)

        self.pub = self.create_publisher(Joy, "joy", 10)
        self.last_rx = None      # node-clock time of the last good packet
        self.connected = False   # True while packets are arriving
        self.create_timer(0.005, self._poll)

        self.get_logger().info(
            f"Listening for tools/joy_bridge_mac.py on udp {bind[0]}:{bind[1]}")

    # -- helpers ---------------------------------------------------------------
    def _dz(self, v):
        """Deadzone with rescale, so output still reaches +-1 at full deflection."""
        if abs(v) <= self.deadzone:
            return 0.0
        s = 1.0 if v > 0 else -1.0
        return s * min(1.0, (abs(v) - self.deadzone) / (1.0 - self.deadzone))

    def _to_joy(self, axes, buttons):
        g = lambda d, k: float(d.get(k, 0.0))  # noqa: E731
        b = lambda k: int(buttons.get(k, 0))   # noqa: E731
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        # SDL: right/down positive, triggers 0..1  ->  joy_linux convention.
        msg.axes = [
            -self._dz(g(axes, "lx")),
            -self._dz(g(axes, "ly")),
            1.0 - 2.0 * max(0.0, g(axes, "lt")),
            -self._dz(g(axes, "rx")),
            -self._dz(g(axes, "ry")),
            1.0 - 2.0 * max(0.0, g(axes, "rt")),
            float(b("left") - b("right")),
            float(b("up") - b("down")),
        ]
        msg.buttons = [b(k) for k in BUTTON_ORDER]
        return msg

    def _neutral(self):
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        msg.buttons = [0] * NUM_BUTTONS
        return msg

    # -- main loop -------------------------------------------------------------
    def _poll(self):
        latest = None
        while True:  # drain the socket, keep only the newest packet
            try:
                data, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            try:
                latest = json.loads(data.decode())
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.get_logger().warn("Dropped a malformed packet", throttle_duration_sec=5.0)

        now = self.get_clock().now()
        if latest is not None:
            self.last_rx = now
            if not self.connected:
                self.get_logger().info("Gamepad stream connected")
                self.connected = True
            self.pub.publish(self._to_joy(latest.get("axes", {}), latest.get("buttons", {})))
        elif self.connected and (now - self.last_rx).nanoseconds * 1e-9 > self.timeout:
            self.get_logger().warn(
                f"No gamepad packets for {self.timeout:.1f} s -- publishing neutral "
                "(deadman released) and going silent")
            self.pub.publish(self._neutral())
            self.connected = False


def main(args=None):
    rclpy.init(args=args)
    node = JoyUdpBridge()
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
