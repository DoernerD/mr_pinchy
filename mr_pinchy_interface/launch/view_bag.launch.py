"""Replay a /pinchy bag (record_bag_dvl) in RViz.

    ros2 launch mr_pinchy_interface view_bag.launch.py bag:=<bag_dir> [rate:=1.0] [loop:=true]
    ... bag:=<bag_dir>_viz rviz_config:=view_bag_viz.rviz     # bag_viz output: velocity arrows + video panel

Everything here runs on its own ROS domain (77, localhost only), so the replay never mixes
with the live robot on domain 0. The bag carries TF and all /pinchy topics; only the tank
model is added. RViz config: view_bag_pinchy.rviz (ctrl_dvl.rviz with the scene camera on).
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

PKG = "mr_pinchy_interface"


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory(PKG)
    tank_urdf = os.path.join(share, "urdf", "watertank_description", "robots", "watertank_default.urdf.xacro")
    sim_time = {"use_sim_time": True}

    tank_state_pub = Node(
        package="robot_state_publisher", executable="robot_state_publisher", name="watertank_state_publisher",
        namespace="pinchy",
        parameters=[{"robot_description": xacro.process_file(tank_urdf).toxml()}, sim_time],
        remappings=[("robot_description", "tank_description")],
    )
    rviz = Node(
        package="rviz2", executable="rviz2", name="rviz2", output="screen",
        arguments=["-d", PathJoinSubstitution([share, "rviz", LaunchConfiguration("rviz_config")])],
        parameters=[sim_time],
    )
    play = ["ros2", "bag", "play", LaunchConfiguration("bag"), "--clock", "--rate", LaunchConfiguration("rate")]
    loop = LaunchConfiguration("loop")

    return LaunchDescription([
        DeclareLaunchArgument("bag", description="Bag directory to replay"),
        DeclareLaunchArgument("rate", default_value="1.0", description="Playback rate"),
        DeclareLaunchArgument("loop", default_value="true", description="Repeat the bag"),
        DeclareLaunchArgument("rviz_config", default_value="view_bag_pinchy.rviz",
                              description="RViz config in this package's rviz/ folder "
                                          "(view_bag_viz.rviz for bags made by bag_viz)"),
        SetEnvironmentVariable("ROS_DOMAIN_ID", "77"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        tank_state_pub,
        rviz,
        ExecuteProcess(cmd=play + ["--loop"], output="screen", condition=IfCondition(loop)),
        ExecuteProcess(cmd=play, output="screen", condition=UnlessCondition(loop)),
    ])
