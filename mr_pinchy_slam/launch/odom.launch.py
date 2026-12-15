"""Dead-reckoning odometry: DVL + gyro + AHRS + depth -> odom -> mr_pinchy/base_link_ekf.

Runs on top of bringup.launch.py (which provides /dvl/velocity, /dvl/imu and
/nucleus_node/ahrs_packets). Publishes /odometry/filtered and the TF
odom -> mr_pinchy/base_link_ekf, plus the static body frames (FLU, sonar, DVL).
Frames are NED (z down), the body frame is FRD, same as the mocap setup.

The estimator is the one of mr_pinchy_interface (dvl_ahrs_bridge + config/ekf_dvl.yaml,
as in teleop_dvl.launch.py); only the odom frame name differs ("odom" here), and the
heading is the absolute AHRS heading (no zero_initial_yaw).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

BASE = "mr_pinchy/base_link_ekf"


def static_tf(child: str, xyz, quat, condition=None) -> Node:
    x, y, z = xyz
    qx, qy, qz, qw = quat
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_tf_" + child.split("/")[-1],
        condition=condition,
        arguments=[
            "--x", str(x), "--y", str(y), "--z", str(z),
            "--qx", str(qx), "--qy", str(qy), "--qz", str(qz), "--qw", str(qw),
            "--frame-id", BASE, "--child-frame-id", child,
        ],
    )


def generate_launch_description() -> LaunchDescription:
    use_sim_time_arg = DeclareLaunchArgument("use_sim_time", default_value="false")
    ekf_config_arg = DeclareLaunchArgument(
        "ekf_config",
        default_value=os.path.join(
            get_package_share_directory("mr_pinchy_interface"), "config", "ekf_dvl.yaml"
        ),
        description="robot_localization config; its top-level key has to match the node name ekf_dvl",
    )
    rviz_arg = DeclareLaunchArgument("rviz", default_value="false",
                                     description="Open RViz with the odometry view")
    legacy_arg = DeclareLaunchArgument(
        "legacy_sonar_frame", default_value="false",
        description="Also publish mr_pinchy/sonar_link (old bags); off live, the lab's "
                    "robot_state_publisher may own that frame")
    use_sim_time = {"use_sim_time": LaunchConfiguration("use_sim_time")}

    # Same body frames as brov_odom_ekf / brov_safe_relative publish.
    body_frames = [
        static_tf("mr_pinchy/base_link_ekf_flu", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
        static_tf("mr_pinchy/sonar_link_ekf", (0.220, 0.0, -0.160), (0.0, -0.259, 0.0, 0.966)),
        static_tf("mr_pinchy/dvl_link", (0.002, -0.106, 0.141), (0.0, 0.0, 0.0, 1.0)),
    ]
    legacy_sonar = static_tf("mr_pinchy/sonar_link", (0.220, 0.0, -0.160), (0.0, -0.259, 0.0, 0.966),
                             condition=IfCondition(LaunchConfiguration("legacy_sonar_frame")))

    # AHRS packet -> /dvl/ahrs (orientation) and /dvl/depth for the EKF.
    ahrs_bridge = Node(
        package="mr_pinchy_interface",
        executable="dvl_ahrs_bridge",
        name="dvl_ahrs_bridge",
        output="screen",
        parameters=[use_sim_time, {"world_frame": "odom"}],
    )

    ekf = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_dvl",
        output="screen",
        parameters=[LaunchConfiguration("ekf_config"), use_sim_time,
                    {"odom_frame": "odom", "world_frame": "odom"}],
    )

    # z-up copy of odom for RViz (NED <-> ENU swap, self-inverse). Published as a
    # CHILD of odom so it can never give odom a second parent.
    odom_enu = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_tf_odom_enu",
        arguments=["--qx", "0.7071068", "--qy", "0.7071068", "--qz", "0", "--qw", "0",
                   "--frame-id", "odom", "--child-frame-id", "odom_enu"],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        condition=IfCondition(LaunchConfiguration("rviz")),
        arguments=["-d", os.path.join(get_package_share_directory("mr_pinchy_slam"), "rviz", "odom.rviz")],
        parameters=[use_sim_time],
    )

    return LaunchDescription([use_sim_time_arg, ekf_config_arg, rviz_arg, legacy_arg,
                              *body_frames, legacy_sonar, ahrs_bridge, ekf, odom_enu, rviz])
