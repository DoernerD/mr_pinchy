"""Same stack as teleop_dvl.launch.py, with the trajectory tracker instead of the joystick teleop.

    odometry/filtered (odometry/mocap with mocap:=true), joy --> trajectory_tracker --> cmd_vel --> low_level_twist_controller --> mavros

The tracker writes cmd_vel directly: there is no collision avoidance, so leave the safety
filter of phd_cbf_ws off (it publishes cmd_vel too).

Procedure: switch ArduSub to ALT_HOLD (or to STABILIZE with ctrl_mode:=3d), drive the robot
to the start pose with the joystick sticks (as in teleop_dvl, without a deadman button), then
press LB. The shape is anchored at the pose and heading at that moment; pressing LB again, or
moving a stick, stops the run and the sticks drive again. After the last lap the robot holds
the end pose until then. Shapes (see control/trajectory.py):

    hold     stay at the start pose
    line     `size` m straight ahead and back
    square   side `size`, from the middle of the front edge, to the right first; the
             square lies behind the start pose
    eight    `size` m ahead and behind, `size`/2 to each side, from the crossing

heading:=fixed keeps the start heading; heading:=path makes the robot face the direction of
travel: it turns on the spot before leaving (45 deg for the eight), at the corners of the
square and at the far end of the line.

mocap:=true (teleop_dvl.launch.py adds mocap_bridge and the second EKF) makes the tracker follow
odometry/mocap, the mocap + DVL + gyro estimate, so the shape is fixed in the tank and the DVL
drift is out of the loop. low_level_twist_controller keeps odometry/filtered for the velocity.

teleop_dvl.launch.py is included with joystick:=false; all its arguments (start_x, start_y,
start_yaw, depth_offset, drivers, ctrl_mode, pilot_gain, rviz, use_sim_time, namespace) can be passed here.

Speeds above about 0.15 m/s need more thrust than ArduSub gives at pilot gain 0.25: raise
JS_GAIN_DEFAULT on the vehicle, pass the same value as pilot_gain, and raise accel with the speed.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PKG = "mr_pinchy_interface"


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("namespace", default_value="pinchy", description="ROS namespace of this robot"),
        DeclareLaunchArgument("use_sim_time", default_value="false", description="Use simulation clock"),
        DeclareLaunchArgument("drivers", default_value="true", description="Start the sonar driver and the joystick"),
        DeclareLaunchArgument("shape", default_value="eight", description="hold, line, square or eight"),
        DeclareLaunchArgument("size", default_value="1.0", description="Size of the shape (m)"),
        DeclareLaunchArgument("speed", default_value="0.1", description="Top speed along the path (m/s)"),
        DeclareLaunchArgument("accel", default_value="0.05", description="Ramp of the speed along the path (m/s^2)"),
        DeclareLaunchArgument("laps", default_value="1", description="Number of laps"),
        DeclareLaunchArgument("heading", default_value="fixed",
                              description="fixed: keep the start heading; path: face the direction of travel"),
        DeclareLaunchArgument("mocap", default_value="false",
                              description="Track on odometry/mocap (mocap + DVL + gyro) instead of odometry/filtered"),
    ]
    odom_topic = PythonExpression(
        ["'odometry/mocap' if '", LaunchConfiguration("mocap"), "' == 'true' else 'odometry/filtered'"])

    stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(PKG), "launch", "teleop_dvl.launch.py")),
        launch_arguments={"joystick": "false"}.items(),
    )

    joy_node = Node(
        package="joy", executable="joy_node", name="joy_node",
        namespace=LaunchConfiguration("namespace"),
        parameters=[{"deadzone": 0.05, "autorepeat_rate": 20.0}],  # steady /joy stream: the tracker stops when it ends
        condition=IfCondition(LaunchConfiguration("drivers")),
    )
    trajectory_tracker = Node(
        package=PKG, executable="trajectory_tracker", name="trajectory_tracker", output="screen",
        namespace=LaunchConfiguration("namespace"),
        parameters=[{
            "use_sim_time": LaunchConfiguration("use_sim_time"),
            "odom_topic": odom_topic,
            "cmd_topic": "cmd_vel",
            "joy_topic": "joy",
            "shape": LaunchConfiguration("shape"),
            "size": ParameterValue(LaunchConfiguration("size"), value_type=float),
            "speed": ParameterValue(LaunchConfiguration("speed"), value_type=float),
            "accel": ParameterValue(LaunchConfiguration("accel"), value_type=float),
            "laps": ParameterValue(LaunchConfiguration("laps"), value_type=int),
            "heading": LaunchConfiguration("heading"),
        }],
    )

    return LaunchDescription([*args, stack, joy_node, trajectory_tracker])
