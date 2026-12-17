"""Open-loop stick steps on the DVL stack, to identify the stick -> velocity response.

    joy --> stick_step_test --> mavros/manual_control/send        (no velocity controller)

Procedure: put ArduSub in ALT_HOLD, start record_bag_dvl, drive to a spot with about 1.5 m
of free water on every side (the joystick sticks drive the robot directly here, at half
stick), then press LB. The sequence runs surge, sway and yaw one after the other; for each
amplitude the stick goes to +A, back to neutral, to -A and back to neutral, so the robot
ends roughly where it started. Pressing LB again or moving a stick pauses the sequence: drive
away from the wall with the sticks, then press LB to repeat the interrupted step and go on.
Keep the recorder running through the pauses. Afterwards:

    step_fit <bag_dir>        prints the model and the controller gains, writes <bag>_steps.png

The default sequence (5 amplitudes, 3 axes, 5 s on, 3 s off) takes 4 minutes. A shorter
one: amplitudes:=0.2,0.5 axes:=surge. teleop_dvl.launch.py is included without the joystick
teleop and without low_level_twist_controller; its other arguments can be passed here.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PKG = "mr_pinchy_interface"


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("namespace", default_value="pinchy", description="ROS namespace of this robot"),
        DeclareLaunchArgument("use_sim_time", default_value="false", description="Use simulation clock"),
        DeclareLaunchArgument("drivers", default_value="true", description="Start the sonar driver and the joystick"),
        DeclareLaunchArgument("axes", default_value="surge,sway,yaw", description="Axes to step, in order"),
        DeclareLaunchArgument("amplitudes", default_value="0.1,0.2,0.4,0.6,0.8",
                              description="Step sizes as fractions of full stick"),
        DeclareLaunchArgument("on_sec", default_value="5.0", description="Time each step is held (s)"),
        DeclareLaunchArgument("off_sec", default_value="3.0", description="Neutral time after each step (s)"),
    ]

    stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(PKG), "launch", "teleop_dvl.launch.py")),
        launch_arguments={"joystick": "false", "low_level": "false"}.items(),
    )

    joy_node = Node(
        package="joy", executable="joy_node", name="joy_node",
        namespace=LaunchConfiguration("namespace"),
        parameters=[{"deadzone": 0.05, "autorepeat_rate": 20.0}],  # steady /joy stream: the test stops when it ends
        condition=IfCondition(LaunchConfiguration("drivers")),
    )
    stick_step_test = Node(
        package=PKG, executable="stick_step_test", name="stick_step_test", output="screen",
        namespace=LaunchConfiguration("namespace"),
        parameters=[{
            "use_sim_time": LaunchConfiguration("use_sim_time"),
            "joy_topic": "joy",
            "state_topic": "mavros/state",
            "manual_control_topic": "mavros/manual_control/send",
            "axes": ParameterValue(LaunchConfiguration("axes"), value_type=str),
            "amplitudes": ParameterValue(LaunchConfiguration("amplitudes"), value_type=str),
            "on_sec": ParameterValue(LaunchConfiguration("on_sec"), value_type=float),
            "off_sec": ParameterValue(LaunchConfiguration("off_sec"), value_type=float),
        }],
    )

    return LaunchDescription([*args, stack, joy_node, stick_step_test])
