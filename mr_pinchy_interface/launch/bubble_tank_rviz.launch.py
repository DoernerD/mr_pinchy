#!/usr/bin/env python3
"""RViz for tank experiments with bubble: rviz/bubble_tank.rviz plus what it needs (tank_viz, tank TF).

Made to run on the Mac in the RoboStack env, next to the stack in the VM: start it with tools/rviz_mac.sh.
It only listens, apart from /viz/* and viz_*/ frames, so it can run during a live experiment.

Arguments
  rviz_config      RViz config (default: rviz/bubble_tank.rviz of this package)
  publish_tank_tf  true: publish tank_base -> mocap here too (same values as watertank_utils' tf_utils_node;
                   a second identical static transform is harmless). Needed in sim and replays without it.
  stamp            now | message, see tank_viz.py
  use_sim_time     false
"""
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Source tree, also through the symlinks of a --symlink-install share/ directory.
PKG_DIR = Path(__file__).resolve().parents[1]


def generate_launch_description() -> LaunchDescription:
    use_sim_time = LaunchConfiguration("use_sim_time")
    return LaunchDescription([
        DeclareLaunchArgument("rviz_config", default_value=str(PKG_DIR / "rviz" / "bubble_tank.rviz")),
        DeclareLaunchArgument("publish_tank_tf", default_value="true"),
        DeclareLaunchArgument("stamp", default_value="now"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        # tank_base (z up, tank floor) -> mocap (x along the tank, z = depth), as watertank_utils publishes it
        Node(
            package="tf2_ros", executable="static_transform_publisher", name="viz_tank_tf",
            arguments=["--x", "0", "--y", "0", "--z", "2.8", "--roll", "3.141592653589793",
                       "--pitch", "0", "--yaw", "0", "--frame-id", "tank_base", "--child-frame-id", "mocap"],
            parameters=[{"use_sim_time": use_sim_time}],
            condition=IfCondition(LaunchConfiguration("publish_tank_tf")),
        ),
        # run from the source file: on the Mac the package is not built, only indexed (tools/rviz_mac.sh)
        ExecuteProcess(
            cmd=[sys.executable, str(PKG_DIR / "mr_pinchy_interface" / "tank_viz.py"), "--ros-args",
                 "-p", ["stamp:=", LaunchConfiguration("stamp")],
                 "-p", ["use_sim_time:=", use_sim_time]],
            name="tank_viz", output="screen",
        ),
        Node(
            package="rviz2", executable="rviz2", name="rviz2", output="screen",
            arguments=["-d", LaunchConfiguration("rviz_config")],
            parameters=[{"use_sim_time": use_sim_time}],
        ),
    ])
