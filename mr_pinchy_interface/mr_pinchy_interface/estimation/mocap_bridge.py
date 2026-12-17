#!/usr/bin/env python3
"""Mocap pose for robot_localization, with the bad samples taken out.

/mocap/mr_pinchy/pose (geometry_msgs/PoseStamped, 100 Hz)
    -> mocap/pose   geometry_msgs/PoseWithCovarianceStamped, stamped with the receive time

The mocap frame is z down and the tracked body frame is FRD, like mr_pinchy/odom and
mr_pinchy/base_link_ekf, so the pose passes through unchanged and only fixed covariances
are attached. The output topic is relative: it follows the node namespace (/pinchy/mocap/pose).

The mocap sometimes mislabels the body, for a few frames or a few seconds: the pose is then
flipped, or tilted, or its heading and position are off by a fixed amount. The Nucleus does
not have this failure, so the fused estimate (odometry/mocap) is the reference: its roll and
pitch come from the AHRS (gravity), and between the mocap samples its heading is carried by the
gyro alone. (The AHRS heading is unsuitable: it is magnetic and was up to 14 deg off during
turns in the tank, bag 2026-12-17.)
A sample is dropped when
    tilt      its body z axis is more than max_tilt_deg from vertical (flipped body),
    jump      it is farther from the last accepted sample than jump_m + max_speed * age
              (age: time since the last accepted sample),
    attitude  its body z axis is more than tilt_slack_deg from that of the fused estimate,
    heading   its yaw differs from the yaw of the fused estimate by more than
              yaw_slack_deg + yaw_drift_deg * age.
The heading tolerance grows with the age so that gyro drift during a long dropout, or a wrong
first sample, cannot lock the mocap out for good. The first track starts once `confirm`
consecutive samples agree with each other. Without a fused estimate (the filter has not
started, or it stopped) attitude and heading are not checked.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


def body_z(q) -> np.ndarray:
    """Body z axis in the world frame, q = (x, y, z, w)."""
    x, y, z, w = q
    return np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])


def tilt(q, reference=(0.0, 0.0, 0.0, 1.0)) -> float:
    """Angle [rad] between the body z axes of q and of the reference (default: vertical)."""
    return math.acos(max(-1.0, min(1.0, float(body_z(q) @ body_z(reference)))))


def yaw_of(q) -> float:
    """Yaw [rad] of the unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class MocapGate:
    """Decides sample by sample whether a mocap pose is passed on."""

    def __init__(self, max_tilt=math.radians(30.0), tilt_slack=math.radians(8.0), yaw_slack=math.radians(5.0),
                 yaw_drift=math.radians(0.5), jump_m=0.03, max_speed=1.0, confirm=50) -> None:
        self.max_tilt, self.tilt_slack, self.yaw_slack, self.yaw_drift = max_tilt, tilt_slack, yaw_slack, yaw_drift
        self.jump_m, self.max_speed, self.confirm = jump_m, max_speed, confirm
        self.dropped = Counter()  # reason -> samples dropped; the node reports and clears it
        self._track = None        # last accepted sample (t, p, yaw)
        self._candidate = None    # last sample of the possible first track
        self._agreeing = 0        # consecutive samples of that track that agree with each other

    def _jumped(self, a, b) -> bool:
        age = b[0] - a[0]
        return age < 0.0 or np.linalg.norm(b[1] - a[1]) > self.jump_m + self.max_speed * age

    def accept(self, t: float, p, q, fused_q) -> bool:
        """fused_q: orientation (x, y, z, w) of the fused estimate at this sample, None without one."""
        reason = self._check(t, np.asarray(p, dtype=float), np.asarray(q, dtype=float), fused_q)
        if reason:
            self.dropped[reason] += 1
        return not reason

    def _check(self, t, p, q, fused_q) -> str:
        norm = np.linalg.norm(q)
        if not (np.isfinite(p).all() and np.isfinite(q).all() and abs(norm - 1.0) < 0.1):
            return "invalid"
        q = q / norm
        if tilt(q) > self.max_tilt:
            self._candidate = None
            return "tilt"
        sample = (t, p, yaw_of(q))
        if self._track is not None:
            if self._jumped(self._track, sample):
                return "jump"
            if fused_q is not None:
                if tilt(q, fused_q) > self.tilt_slack:
                    return "attitude"
                if abs(wrap(sample[2] - yaw_of(fused_q))) > self.yaw_slack + self.yaw_drift * (t - self._track[0]):
                    return "heading"
            self._track = sample
            return ""
        # No track yet: count the consecutive samples that agree with each other.
        follows = (self._candidate is not None and not self._jumped(self._candidate, sample)
                   and abs(wrap(sample[2] - self._candidate[2])) <= self.yaw_slack)
        self._agreeing = self._agreeing + 1 if follows else 1
        self._candidate = sample
        if self._agreeing < self.confirm:
            return "start"
        self._track = sample
        return ""


def main(args=None) -> None:
    import rclpy
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data

    class MocapBridge(Node):
        def __init__(self) -> None:
            super().__init__("mocap_bridge")
            self.declare_parameter("pose_topic", "/mocap/mr_pinchy/pose")
            self.declare_parameter("world_frame", "mocap")
            self.declare_parameter("position_std", 0.02)
            self.declare_parameter("orientation_std_deg", 2.0)
            self.declare_parameter("fused_topic", "odometry/mocap")  # reference: output of ekf_mocap
            self.declare_parameter("fused_timeout_sec", 0.5)
            self.declare_parameter("max_tilt_deg", 30.0)
            self.declare_parameter("tilt_slack_deg", 8.0)
            self.declare_parameter("yaw_slack_deg", 5.0)
            self.declare_parameter("yaw_drift_deg", 0.5)   # per second since the last accepted sample
            self.declare_parameter("max_speed", 1.0)
            value = lambda name: self.get_parameter(name).value  # noqa: E731
            self._gate = MocapGate(max_tilt=math.radians(value("max_tilt_deg")),
                                   tilt_slack=math.radians(value("tilt_slack_deg")),
                                   yaw_slack=math.radians(value("yaw_slack_deg")),
                                   yaw_drift=math.radians(value("yaw_drift_deg")), max_speed=value("max_speed"))
            self._fused_timeout = value("fused_timeout_sec")
            self._fused_q, self._fused_time = None, 0.0
            self._world_frame = value("world_frame")
            position_var = value("position_std") ** 2
            orientation_var = math.radians(value("orientation_std_deg")) ** 2
            self._covariance = np.diag([position_var] * 3 + [orientation_var] * 3).ravel().tolist()
            self._received = self._passed = 0
            self._pub = self.create_publisher(PoseWithCovarianceStamped, "mocap/pose", 10)
            # best effort: matches a reliable and a best-effort mocap publisher alike
            self.create_subscription(PoseStamped, value("pose_topic"), self._callback, qos_profile_sensor_data)
            self.create_subscription(Odometry, value("fused_topic"), self._fused_callback, 10)
            self.create_timer(5.0, self._report)
            self.get_logger().info(
                f"mocap bridge: {value('pose_topic')} -> mocap/pose, checked against {value('fused_topic')}")

        def _fused_callback(self, msg: Odometry) -> None:
            o = msg.pose.pose.orientation
            self._fused_q = (o.x, o.y, o.z, o.w)
            self._fused_time = self.get_clock().now().nanoseconds * 1e-9

        def _callback(self, msg: PoseStamped) -> None:
            now = self.get_clock().now()
            t = now.nanoseconds * 1e-9
            p, o = msg.pose.position, msg.pose.orientation
            fused_q = self._fused_q if t - self._fused_time < self._fused_timeout else None
            self._received += 1
            if not self._gate.accept(t, (p.x, p.y, p.z), (o.x, o.y, o.z, o.w), fused_q):
                return
            self._passed += 1
            out = PoseWithCovarianceStamped()
            out.header.stamp = now.to_msg()
            out.header.frame_id = self._world_frame
            out.pose.pose = msg.pose
            out.pose.covariance = self._covariance
            self._pub.publish(out)

        def _report(self) -> None:
            if self._received == 0:
                self.get_logger().warn("no mocap pose in the last 5 s", throttle_duration_sec=30.0)
            elif self._passed < 0.9 * self._received:
                reasons = ", ".join(f"{reason} {count}" for reason, count in self._gate.dropped.most_common())
                self.get_logger().warn(
                    f"mocap: passed {self._passed} of {self._received} samples in the last 5 s (dropped: {reasons})")
            self._received = self._passed = 0
            self._gate.dropped.clear()

    rclpy.init(args=args)
    node = MocapBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
