#!/usr/bin/env python3
"""Trajectory tracker: odometry -> body velocity command for low_level_twist_controller.

    odometry/filtered --> trajectory_tracker --> cmd_vel --> low_level_twist_controller --> mavros

Press the start button (LB) to start: the shape (see trajectory.py) is anchored at the
current pose and heading. Press it again to stop. After the last lap the tracker holds the
end pose until it is stopped. It also stops when the joystick or the odometry goes silent.
The heading reference is the start heading (heading:=fixed) or the direction of travel
(heading:=path).

While no trajectory runs, the joystick sticks drive the robot (same sticks and speeds as
teleop_dvl, no deadman button). Moving a stick during a run stops the run and takes over.
With the sticks centred nothing is published, so low_level_twist_controller sends neutral
sticks.

There is no collision avoidance: the command goes straight to cmd_vel, past the safety filter.
In the low-level controller's 2d mode the heave part of the command is a climb-rate request
to ArduSub, which holds the depth.
"""
from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy

from mr_pinchy_interface.control.trajectory import make_trajectory, rot_z, tracking_command
from mr_pinchy_interface.utils import quat_to_rpy, rpy_to_quat

RATE_HZ = 20.0
R_MAX = 0.5           # rad/s, yaw rate command limit
ODOM_TIMEOUT = 0.3    # s
JOY_TIMEOUT = 0.5     # s
PATH_STEP = 0.2       # s between the points of the reference path

# Joystick driving: left stick = surge / sway, right stick = heave / yaw.
SURGE_AXIS, SWAY_AXIS, HEAVE_AXIS, YAW_AXIS = 1, 0, 4, 3
STICK_SPEED = 0.2     # m/s at full stick
STICK_YAW_RATE = 0.3  # rad/s at full stick
STICK_DEADZONE = 0.1  # stick deflections below this count as centred


class TrajectoryTracker(Node):
    def __init__(self) -> None:
        super().__init__("trajectory_tracker")

        self.declare_parameter("odom_topic", "odometry/filtered")
        self.declare_parameter("cmd_topic", "cmd_vel")
        self.declare_parameter("joy_topic", "joy")
        self.declare_parameter("start_button", 4)   # LB: press to start, press again to stop
        self.declare_parameter("shape", "eight")    # hold, line, square, eight
        self.declare_parameter("size", 1.0)         # m
        self.declare_parameter("speed", 0.1)        # m/s, top speed along the path
        self.declare_parameter("accel", 0.05)       # m/s^2, ramp of the reference speed
        self.declare_parameter("laps", 1)
        self.declare_parameter("heading", "fixed")  # fixed: start heading; path: direction of travel
        self.declare_parameter("kp_xy", 0.4)        # 1/s, position feedback
        self.declare_parameter("kp_z", 0.4)         # 1/s
        self.declare_parameter("k_yaw", 0.5)        # 1/s, heading feedback

        def param(name: str):
            return self.get_parameter(name).value

        self._start_button = int(param("start_button"))
        speed = float(param("speed"))
        self._trajectory = make_trajectory(str(param("shape")), float(param("size")), speed, float(param("accel")),
                                           int(param("laps")), str(param("heading")))
        self._v_max = 1.5 * speed  # command limit: the reference speed plus room for feedback
        self._kp = np.array([param("kp_xy"), param("kp_xy"), param("kp_z")], dtype=float)
        self._k_yaw = float(param("k_yaw"))

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._cmd_pub = self.create_publisher(TwistStamped, str(param("cmd_topic")), qos)
        self._ref_pub = self.create_publisher(PoseStamped, "~/reference", qos)
        self._path_pub = self.create_publisher(Path, "~/path", latched)
        self.create_subscription(Odometry, str(param("odom_topic")), self._odom_cb, 10)
        self.create_subscription(Joy, str(param("joy_topic")), self._joy_cb, 10)

        self._odom: Odometry | None = None
        self._last_odom_sec = 0.0
        self._last_joy_sec = 0.0
        self._was_pressed = True  # a button already down at startup does not count as a press
        self._was_moved = False   # a stick was deflected in the previous joystick message
        self._tracking = False
        self._t0 = 0.0            # start time
        self._p0 = np.zeros(3)    # start position and heading: the anchor of the shape
        self._yaw0 = 0.0
        self.create_timer(1.0 / RATE_HZ, self._tick)
        self.get_logger().info(
            f"trajectory_tracker: shape={param('shape')}, size={param('size')} m, speed={speed} m/s, "
            f"laps={param('laps')}, heading={param('heading')}, duration={self._trajectory.duration:.0f} s; "
            f"press button {self._start_button} to start or stop"
        )

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        self._odom = msg
        self._last_odom_sec = self._now()

    def _joy_cb(self, msg: Joy) -> None:
        self._last_joy_sec = self._now()
        pressed = len(msg.buttons) > self._start_button and msg.buttons[self._start_button] == 1
        if pressed and not self._was_pressed:
            if self._tracking:
                self._stop("button pressed")
            else:
                self._start()
        self._was_pressed = pressed

        nu, r = self._stick_command(msg)
        moved = bool(np.any(nu) or r)
        if moved and self._tracking:
            self._stop("stick moved, joystick takes over")
        if not self._tracking and (moved or self._was_moved):  # one zero command when the sticks return to centre
            self._publish_cmd(nu, r)
        self._was_moved = moved

    def _stick_command(self, msg: Joy) -> tuple[np.ndarray, float]:
        """Body velocity [surge, sway, heave] and yaw rate (FRD) asked for by the sticks."""
        if len(msg.axes) <= max(SURGE_AXIS, SWAY_AXIS, HEAVE_AXIS, YAW_AXIS):
            return np.zeros(3), 0.0
        axes = np.array(msg.axes, dtype=float)
        axes[np.abs(axes) < STICK_DEADZONE] = 0.0
        # Stick up and stick left are positive; FRD has y to the right, z down, yaw clockwise.
        nu = STICK_SPEED * np.array([axes[SURGE_AXIS], -axes[SWAY_AXIS], -axes[HEAVE_AXIS]])
        return nu, -STICK_YAW_RATE * axes[YAW_AXIS]

    def _pose(self) -> tuple[np.ndarray, float]:
        """Position and yaw of the latest odometry."""
        pose = self._odom.pose.pose
        q = pose.orientation
        return np.array([pose.position.x, pose.position.y, pose.position.z]), quat_to_rpy(q.x, q.y, q.z, q.w)[2]

    def _start(self) -> None:
        if self._odom is None or self._now() - self._last_odom_sec > ODOM_TIMEOUT:
            self.get_logger().warn("No fresh odometry; not starting.")
            return
        self._p0, self._yaw0 = self._pose()
        self._t0 = self._now()
        self._tracking = True
        self._publish_path()
        self.get_logger().info(
            f"Tracking started at x={self._p0[0]:.2f}, y={self._p0[1]:.2f}, z={self._p0[2]:.2f}, "
            f"yaw={np.degrees(self._yaw0):.0f} deg"
        )

    def _stop(self, reason: str) -> None:
        self._tracking = False
        self._publish_cmd(np.zeros(3), 0.0)  # brake; then the low-level controller times out to neutral
        self.get_logger().info(f"Tracking stopped: {reason}.")

    def _reference(self, t: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Reference position, velocity, yaw and yaw rate in the odometry frame, t seconds after the start."""
        p_local, v_local, yaw_local, yaw_rate = self._trajectory.sample(t)
        R0 = rot_z(self._yaw0)
        return self._p0 + R0 @ p_local, R0 @ v_local, self._yaw0 + yaw_local, yaw_rate

    def _tick(self) -> None:
        if not self._tracking:
            return
        now = self._now()
        if now - self._last_odom_sec > ODOM_TIMEOUT:
            self._stop("odometry timeout")
            return
        if now - self._last_joy_sec > JOY_TIMEOUT:
            self._stop("joystick timeout")
            return

        p, yaw = self._pose()
        p_ref, v_ref, yaw_ref, yaw_rate_ref = self._reference(now - self._t0)
        nu, r = tracking_command(p_ref, v_ref, yaw_ref, yaw_rate_ref, p, yaw, self._kp, self._k_yaw, self._v_max, R_MAX)
        self._publish_cmd(nu, r)
        self._ref_pub.publish(self._pose_msg(p_ref, yaw_ref))

    def _publish_cmd(self, nu: np.ndarray, r: float) -> None:
        if self._odom is None:
            return
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._odom.child_frame_id  # body frame of the odometry (FRD)
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = (float(v) for v in nu)
        msg.twist.angular.z = float(r)
        self._cmd_pub.publish(msg)

    def _pose_msg(self, p: np.ndarray, yaw: float) -> PoseStamped:
        """Pose in the odometry frame."""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._odom.header.frame_id
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in p)
        o = msg.pose.orientation
        o.x, o.y, o.z, o.w = rpy_to_quat(0.0, 0.0, yaw)
        return msg

    def _publish_path(self) -> None:
        path = Path()
        path.header = self._pose_msg(self._p0, self._yaw0).header
        times = np.arange(0.0, self._trajectory.duration + PATH_STEP, PATH_STEP)
        references = [self._reference(t) for t in times]
        path.poses = [self._pose_msg(p_ref, yaw_ref) for p_ref, _, yaw_ref, _ in references]
        self._path_pub.publish(path)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrajectoryTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
