"""Teleop stack on mocap odometry (root namespace, no /pinchy prefix).

    joystick --> /mr_pinchy/cmd_vel_ref --> safety filter --> /mr_pinchy/cmd_vel --> low_level_twist_controller --> /mavros

Estimator: brov_odom_ekf fuses the mocap pose with the DVL and gyro ->
/mocap/mr_pinchy/odom_ekf and mocap -> mr_pinchy/base_link_ekf. The low-level twist
controller runs in its default 2d mode (ArduSub in ALT_HOLD) with the tank box check on.

Note: bringup.launch.py runs in /pinchy by default, so /mavros/manual_control/send from
this stack does not reach that mavros. teleop_dvl.launch.py is the mocap-free stack.
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

PKG = "mr_pinchy_interface"


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("rviz_config", description="Absolute path to RViz config file",
                              default_value=PathJoinSubstitution([FindPackageShare(PKG), "rviz", "watertank.rviz"])),
        DeclareLaunchArgument("use_sim_time", default_value="false", description="Use simulation clock"),
    ]
    use_sim_time = {"use_sim_time": LaunchConfiguration("use_sim_time")}

    def pkg_node(executable: str) -> Node:
        return Node(package=PKG, executable=executable, name=executable, output="screen", parameters=[use_sim_time])

    # --- Estimator, sonar and control (node defaults are the mocap-stack topics) ---------
    ekf_odom = pkg_node("brov_odom_ekf")
    low_level_twist_controller = pkg_node("low_level_twist_controller")
    sonar_filter = pkg_node("sonar_filter")
    sonar_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("waterlinked_sonar_3d15"), "launch", "sonar_3d15.launch.py")),
    )

    # --- Teleop ------------------------------------------------------------------
    joy_node = Node(
        package="joy", executable="joy_node", name="joy_node",
        parameters=[{"deadzone": 0.05, "autorepeat_rate": 20.0}],
    )
    teleop_node = Node(
        package="teleop_twist_joy", executable="teleop_node", name="teleop_twist_joy",
        parameters=[{
            "axis_linear.x": 1, "scale_linear.x": 0.2, "scale_linear_turbo.x": 0.6,   # surge, left stick Y
            "axis_linear.y": 0, "scale_linear.y": 0.2,                                 # sway, left stick X
            "axis_linear.z": 4, "scale_linear.z": 0.2,                                 # heave, right stick Y
            "axis_angular.yaw": 3, "scale_angular.yaw": 0.3,                           # yaw, right stick X
            "enable_button": 5, "require_enable_button": True,                         # deadman on RB
            "publish_stamped_twist": True,
            "frame": "mr_pinchy/base_link_ekf_flu",
        }],
        remappings=[("/cmd_vel", "/mr_pinchy/cmd_vel_ref")],
    )

    # --- Visualization -------------------------------------------------------------
    tank_urdf = os.path.join(get_package_share_directory(PKG),
                             "urdf", "watertank_description", "robots", "watertank_default.urdf.xacro")
    tank_state_pub = Node(
        package="robot_state_publisher", executable="robot_state_publisher", name="watertank_state_publisher",
        parameters=[{"robot_description": xacro.process_file(tank_urdf).toxml()}, use_sim_time],
        remappings=[("robot_description", "tank_description")],
    )
    rviz_node = Node(
        package="rviz2", executable="rviz2", name="rviz2", output="screen",
        arguments=["-d", LaunchConfiguration("rviz_config")],
        parameters=[use_sim_time],
    )

    return LaunchDescription([
        *args,
        ekf_odom,
        low_level_twist_controller,
        sonar_filter,
        sonar_launch,
        joy_node,
        teleop_node,
        tank_state_pub,
        rviz_node,
    ])
