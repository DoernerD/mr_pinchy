"""Same stack as teleop_dvl.launch.py, with the waypoint controller instead of the joystick.

    waypoint MPC --> cmd_vel_ref --> safety_filter (phd_cbf_ws) --> cmd_vel --> low_level_twist_controller --> mavros

teleop_dvl.launch.py is included with joystick:=false, so frames, estimator, sonar,
low-level twist controller and RViz are identical; only the source of cmd_vel_ref changes. All of
teleop_dvl's arguments (start_x, start_y, start_yaw, depth_offset, drivers, ctrl_mode,
rviz, use_sim_time, namespace) can be passed here too.

Goal: by default the start pose of the DVL odometry, i.e. (0, 0, yaw 0) in mr_pinchy/odom,
so the robot holds the pose it was launched at. Change it with goal_x / goal_y / goal_yaw
(rad) / goal_frame, or send one from RViz with "2D Goal Pose" (/pinchy/goal_pose, in map).
The controller moves in the horizontal plane and heading only, at most 0.15 m/s, and
commands zero within 0.1 m / 0.1 rad of the goal; depth is held by ArduSub (ALT_HOLD).

Safety filter, second terminal (phd_cbf_ws env), as with the joystick:
    ros2 launch phd_bcbf start_real_pinchy.launch.py cbf_obstacle_source:=particle
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PKG = "mr_pinchy_interface"


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("namespace", default_value="pinchy", description="ROS namespace of this robot"),
        DeclareLaunchArgument("use_sim_time", default_value="false", description="Use simulation clock"),
        DeclareLaunchArgument("goal_x", default_value="0.0", description="Goal x in goal_frame (m)"),
        DeclareLaunchArgument("goal_y", default_value="0.0", description="Goal y in goal_frame (m)"),
        DeclareLaunchArgument("goal_yaw", default_value="0.0", description="Goal heading in goal_frame (rad)"),
        DeclareLaunchArgument("goal_frame", default_value="mr_pinchy/odom",
                              description="Frame of the goal; mr_pinchy/odom = DVL start frame"),
    ]

    stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(PKG), "launch", "teleop_dvl.launch.py")),
        launch_arguments={"joystick": "false"}.items(),
    )

    waypoint_controller = Node(
        package=PKG, executable="brov_ctrl_waypoint_twist", name="brov_ctrl_waypoint_twist", output="screen",
        namespace=LaunchConfiguration("namespace"),
        parameters=[{
            "use_sim_time": LaunchConfiguration("use_sim_time"),
            "odom_topic": "odometry/filtered",
            "cmd_topic": "cmd_vel_ref",
            "goal_topic": "goal_pose",
            "goal_x": ParameterValue(LaunchConfiguration("goal_x"), value_type=float),
            "goal_y": ParameterValue(LaunchConfiguration("goal_y"), value_type=float),
            "goal_yaw": ParameterValue(LaunchConfiguration("goal_yaw"), value_type=float),
            "goal_frame": ParameterValue(LaunchConfiguration("goal_frame"), value_type=str),
        }],
    )

    return LaunchDescription([*args, stack, waypoint_controller])
