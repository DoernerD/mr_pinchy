#!/usr/bin/env python3
"""Repack Nucleus AHRS packets for robot_localization.

nucleus_node/ahrs_packets (interfaces/AHRS)
    -> dvl/ahrs     sensor_msgs/Imu                          orientation only
    -> dvl/depth    geometry_msgs/PoseWithCovarianceStamped  z = pressure depth

Topics are relative, so they follow the node namespace (e.g. /pinchy/dvl/ahrs).
Conventions: the odom frame (mr_pinchy/odom) is NED (z down) and the body frame mr_pinchy/base_link_ekf
is FRD, exactly what the Nucleus AHRS reports. Only fixed covariances are attached.

zero_initial_yaw: the first heading reading is subtracted from all later ones, so the
odom frame is the robot's start frame (x = start heading) instead of magnetic north.
Roll and pitch stay absolute; later yaw still follows the magnetometer (no gyro drift).
"""
import math


def yaw_of(q) -> float:
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rotate_yaw(q, angle: float):
    """Rotate orientation q (x, y, z, w) about the world z axis: q_z(angle) * q."""
    x, y, z, w = q
    s, c = math.sin(0.5 * angle), math.cos(0.5 * angle)
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from interfaces.msg import AHRS
from rclpy.node import Node
from sensor_msgs.msg import Imu


class DvlAhrsBridge(Node):
    def __init__(self) -> None:
        super().__init__("dvl_ahrs_bridge")
        self.declare_parameter("input_topic", "nucleus_node/ahrs_packets")
        self.declare_parameter("imu_frame", "mr_pinchy/dvl_link")
        self.declare_parameter("world_frame", "mr_pinchy/odom")
        self.declare_parameter("orientation_std_deg", 2.0)
        self.declare_parameter("depth_std", 0.05)
        self.declare_parameter("depth_offset", 0.0)  # z = depth - depth_offset
        self.declare_parameter("zero_initial_yaw", False)

        self._zero_initial_yaw = bool(self.get_parameter("zero_initial_yaw").value)
        self._yaw0: float | None = None
        self._imu_frame = self.get_parameter("imu_frame").value
        self._world_frame = self.get_parameter("world_frame").value
        self._ori_var = math.radians(self.get_parameter("orientation_std_deg").value) ** 2
        self._depth_var = self.get_parameter("depth_std").value ** 2
        self._depth_offset = self.get_parameter("depth_offset").value

        self._imu_pub = self.create_publisher(Imu, "dvl/ahrs", 10)
        self._depth_pub = self.create_publisher(PoseWithCovarianceStamped, "dvl/depth", 10)
        self.create_subscription(
            AHRS, self.get_parameter("input_topic").value, self._callback, 10
        )
        self.get_logger().info("AHRS/depth bridge ready")

    def _callback(self, msg: AHRS) -> None:
        q = (msg.quaternion_x, msg.quaternion_y, msg.quaternion_z, msg.quaternion_w)
        if not all(math.isfinite(v) for v in q) or abs(sum(v * v for v in q) - 1.0) > 0.1:
            self.get_logger().warn("AHRS quaternion invalid, skipping", throttle_duration_sec=5.0)
            return
        if self._zero_initial_yaw:
            if self._yaw0 is None:
                self._yaw0 = yaw_of(q)
                self.get_logger().info(f"Start heading {math.degrees(self._yaw0):.1f} deg -> yaw 0")
            q = rotate_yaw(q, -self._yaw0)

        imu = Imu()
        imu.header.stamp = msg.system_timestamp
        imu.header.frame_id = self._imu_frame
        imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = q
        imu.orientation_covariance = [self._ori_var, 0.0, 0.0,
                                      0.0, self._ori_var, 0.0,
                                      0.0, 0.0, self._ori_var]
        imu.angular_velocity_covariance[0] = -1.0  # not provided
        imu.linear_acceleration_covariance[0] = -1.0
        self._imu_pub.publish(imu)

        if math.isfinite(msg.depth):
            pose = PoseWithCovarianceStamped()
            pose.header.stamp = msg.system_timestamp
            pose.header.frame_id = self._world_frame
            pose.pose.pose.position.z = float(msg.depth) - self._depth_offset
            pose.pose.pose.orientation.w = 1.0
            pose.pose.covariance[14] = self._depth_var
            self._depth_pub.publish(pose)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DvlAhrsBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
