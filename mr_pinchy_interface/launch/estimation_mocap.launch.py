"""Estimation only, for checking the mocap + DVL + gyro fusion in RViz. No controller runs.

    /mocap/mr_pinchy/pose --> mocap_bridge --> mocap/pose --+
    DVL velocity, gyro, AHRS roll and pitch ----------------+--> ekf_mocap --> odometry/mocap, mocap -> mr_pinchy/odom
    DVL velocity, gyro, AHRS attitude, pressure depth ---------> ekf_dvl   --> odometry/filtered, mr_pinchy/odom -> base

This is teleop_dvl.launch.py with mocap:=true and without the joystick, the teleop and
low_level_twist_controller; its other arguments can be passed here. Drive the robot from QGC
or Cockpit (manual_mode) and watch RViz (rviz/estimation_mocap.rviz):

    Fused pose           odometry/mocap; it should follow the mocap pose and stay smooth
    Mocap pose (bridge)  mocap/pose, what the filter is given
    Mocap pose (raw)     /mocap/mr_pinchy/pose, with the flips and jumps the bridge drops
    TF mr_pinchy/odom    start frame of the DVL odometry: how far it moves is the DVL drift

With the mocap occluded the fused pose carries on with the DVL and the gyro; mocap_bridge
warns when it passes less than 90 % of the samples or receives none.

    ros2 launch mr_pinchy_interface estimation_mocap.launch.py
    record_bag_dvl    # optional, in a second terminal
"""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

PKG = "mr_pinchy_interface"


def generate_launch_description() -> LaunchDescription:
    stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(PKG), "launch", "teleop_dvl.launch.py"])),
        launch_arguments={
            "mocap": "true", "joystick": "false", "low_level": "false",
            "rviz_config": PathJoinSubstitution([FindPackageShare(PKG), "rviz", "estimation_mocap.rviz"]),
        }.items(),
    )
    return LaunchDescription([stack])
