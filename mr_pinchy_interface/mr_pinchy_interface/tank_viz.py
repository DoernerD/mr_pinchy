#!/usr/bin/env python3
"""tank_viz -- feeds rviz/bubble_tank.rviz: TF, models and trails for the tank.

The vehicle stack publishes odometry but no TF for it (the EKF runs with publish_tf: false, and the frame
name in its odometry already has another parent in /tf), so RViz has nothing to hang the vehicle model on.
This node fills that gap and nothing else. It only subscribes and publishes under /viz and viz_*/ frames,
so it is safe to run next to a live experiment.

Self-contained on purpose (rclpy and standard messages only, no imports from this package): the Mac runs
it straight from the source tree in the RoboStack env, see tools/rviz_mac.sh.

Publishes
- TF mocap -> viz_ekf/bubble    from the EKF odometry
- TF mocap -> viz_mocap/bubble  from the raw mocap pose
- /viz/bubble/goal              the MPC goal (PoseStamped)
- /viz/tank_description, /viz/bubble_description (latched URDF strings for RViz RobotModel displays;
  the same vehicle URDF serves both, its link is bubble, under the display's TF Prefix viz_ekf or viz_mocap)
- /viz/bubble/ekf_trail, /viz/bubble/mocap_trail (nav_msgs/Path, last ``trail_seconds``)

Body convention: the topics carry their own (EKF odometry and goals FLU as in REP-103, the mocap pose FRD,
see ekf_real.yaml); everything drawn here is turned to ``display_body`` (FRD by default, like the missions
and the z-down mocap frame: at zero attitude the vehicle's axes line up with the mocap axes).

TF stamps are the arrival time (``stamp: now``) by default: the mocap computer's clock is not this one,
and RViz drops transforms that look too old or too new. Use ``stamp: message`` when replaying a bag
with --clock and use_sim_time.
"""
from __future__ import annotations

import math
import os
import re
from collections import deque

import rclpy
from geometry_msgs.msg import PoseStamped, Quaternion, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

PKG = "mr_pinchy_interface"

# Tank mesh pose in tank_base, as in urdf/watertank_description/urdf/watertank.urdf.xacro.
TANK_URDF = f"""<?xml version="1.0"?>
<robot name="watertank">
  <link name="tank_base">
    <visual>
      <origin xyz="4.5 0 1.5" rpy="{-math.pi} 0 0"/>
      <geometry><mesh filename="package://{PKG}/urdf/watertank_description/mesh/watertank.dae" scale="1 1 1"/></geometry>
    </visual>
  </link>
</robot>
"""


def _package_dir() -> str:
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory(PKG)
    except Exception:  # running from the source tree without the package being indexed
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def _flip_origin(m: re.Match) -> str:
    """<origin> of a FLU link expressed in the FRD link: rotated 180 deg about x."""
    x, y, z = map(float, m.group(1).split())
    R = _rpy_matrix(*map(float, m.group(2).split()))
    R = [R[0], [-v for v in R[1]], [-v for v in R[2]]]            # Rx(pi) @ R
    pitch = math.asin(max(-1.0, min(1.0, -R[2][0])))
    roll, yaw = math.atan2(R[2][1], R[2][2]), math.atan2(R[1][0], R[0][0])
    return f'<origin xyz="{x:g} {-y:g} {-z:g}" rpy="{roll:.6f} {pitch:.6f} {yaw:.6f}"/>'


def vehicle_urdf(link: str, body: str = "flu") -> str:
    """urdf/bluerov2_heavy.urdf.xacro with its one argument filled in (no xacro on the Mac); its link is FLU,
    with ``body: frd`` the visuals are turned so that the link is FRD."""
    with open(os.path.join(_package_dir(), "urdf", "bluerov2_heavy.urdf.xacro")) as f:
        lines = [ln for ln in f if "<xacro:arg" not in ln and "<xacro:property" not in ln]
    urdf = "".join(lines).replace("${base_link_name}", link)
    if body == "frd":
        urdf = re.sub(r'<origin xyz="([^"]*)" rpy="([^"]*)"\s*/>', _flip_origin, urdf)
    return urdf


def q_mul(a: Quaternion, b: tuple) -> Quaternion:
    bx, by, bz, bw = b
    w = a.w * bw - a.x * bx - a.y * by - a.z * bz
    x = a.w * bx + a.x * bw + a.y * bz - a.z * by
    y = a.w * by - a.x * bz + a.y * bw + a.z * bx
    z = a.w * bz + a.x * by - a.y * bx + a.z * bw
    sg = -1.0 if w < 0 else 1.0   # same rotation, w >= 0 for readable echoes
    return Quaternion(w=sg * w, x=sg * x, y=sg * y, z=sg * z)


RX_PI = (1.0, 0.0, 0.0, 0.0)  # 180 deg about body x: FLU <-> FRD


class TankViz(Node):
    def __init__(self):
        super().__init__("tank_viz")
        dp = self.declare_parameter
        dp("ekf_odom_topic", "/mr_pinchy/ekf/odom")
        dp("ekf_body", "flu")
        dp("mocap_pose_topic", "/mocap/bubble/pose")
        dp("mocap_body", "frd")
        dp("goal_topic", "/bluerov/goal_pose")
        dp("goal_body", "flu")
        dp("display_body", "frd")             # frd | flu: how the vehicle and the goal are drawn
        dp("world_frame", "mocap")            # used when a message has no frame_id
        dp("trail_seconds", 30.0)
        dp("trail_rate_hz", 10.0)
        dp("stamp", "now")                   # now | message
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.world = str(g("world_frame"))
        self.display_body = str(g("display_body")).lower()
        flip = lambda body: str(body).lower() != self.display_body  # noqa: E731
        self.ekf_flip, self.mocap_flip, self.goal_flip = flip(g("ekf_body")), flip(g("mocap_body")), flip(g("goal_body"))
        self.use_msg_stamp = str(g("stamp")) == "message"
        self.trail_s = float(g("trail_seconds"))
        self.trail_dt = 1.0 / max(float(g("trail_rate_hz")), 0.1)

        self.tf = TransformBroadcaster(self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_publisher(String, "/viz/tank_description", latched).publish(String(data=TANK_URDF))
        self.create_publisher(String, "/viz/bubble_description", latched).publish(
            String(data=vehicle_urdf("bubble", self.display_body)))
        self.trail_pub = {k: self.create_publisher(Path, f"/viz/bubble/{k}_trail", 1) for k in ("ekf", "mocap")}
        self.goal_pub = self.create_publisher(PoseStamped, "/viz/bubble/goal", latched)

        self.trail = {k: deque() for k in ("ekf", "mocap")}
        self.last_trail = {k: -1e9 for k in ("ekf", "mocap")}

        self.create_subscription(Odometry, str(g("ekf_odom_topic")), self.on_ekf, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, str(g("mocap_pose_topic")), self.on_mocap, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, str(g("goal_topic")), self.on_goal, 10)

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, key, header, pose, flip, child):
        stamp = header.stamp if self.use_msg_stamp else self.get_clock().now().to_msg()
        frame = header.frame_id or self.world
        q = q_mul(pose.orientation, RX_PI) if flip else pose.orientation
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, frame, child
        p = pose.position
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
        t.transform.rotation = q
        self.tf.sendTransform(t)

        now = self.now_s()
        if now - self.last_trail[key] < self.trail_dt:
            return
        self.last_trail[key] = now
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = stamp, frame
        ps.pose.position, ps.pose.orientation = p, q
        trail = self.trail[key]
        trail.append((now, ps))
        while trail and now - trail[0][0] > self.trail_s:
            trail.popleft()
        path = Path()
        path.header.stamp, path.header.frame_id = stamp, frame
        path.poses = [x[1] for x in trail]
        self.trail_pub[key].publish(path)

    def on_ekf(self, msg: Odometry):
        self._on_pose("ekf", msg.header, msg.pose.pose, self.ekf_flip, "viz_ekf/bubble")

    def on_mocap(self, msg: PoseStamped):
        self._on_pose("mocap", msg.header, msg.pose, self.mocap_flip, "viz_mocap/bubble")

    def on_goal(self, msg: PoseStamped):
        if self.goal_flip:
            msg.pose.orientation = q_mul(msg.pose.orientation, RX_PI)
        msg.header.frame_id = msg.header.frame_id or self.world
        self.goal_pub.publish(msg)


def main():
    rclpy.init()
    node = TankViz()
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
