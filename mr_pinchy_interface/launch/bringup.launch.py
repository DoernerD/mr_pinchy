#!/usr/bin/env python3
"""Sensors and autopilot link of mr_pinchy, in the robot namespace (default /pinchy).

    mavros (ArduSub over BlueOS), Nucleus DVL driver + DVL/IMU bridges, 3D-15 sonar driver

Run this first; teleop_dvl.launch.py or waypoint_dvl.launch.py then add estimation and control.
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace, SetRemap
from launch.launch_description_sources import AnyLaunchDescriptionSource, PythonLaunchDescriptionSource

def generate_launch_description():
    # Everything below runs in this namespace (/pinchy/mavros/..., /pinchy/dvl/velocity, ...),
    # so it does not clash with other robots on the network (e.g. /bubble/mavros/...).
    namespace_arg = DeclareLaunchArgument(
        "namespace",
        default_value="pinchy",
        description="ROS namespace of this robot",
    )

    fcu_url_arg = DeclareLaunchArgument(
        "fcu_url",
        default_value="tcp://192.168.32.110:5777",  # BlueOS MAVLink TCP server (lab network)
        description="MAVROS FCU connection URL",
    )

    dvl_ip_arg = DeclareLaunchArgument(
        "dvl_ip",
        default_value="192.168.32.23",
        description="Nucleus DVL IP (lab network; was 192.168.2.23 on the tether)",
    )

    sonar_pkg = get_package_share_directory('waterlinked_sonar_3d15')
    sonar_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sonar_pkg, 'launch', 'sonar_3d15.launch.py')
        )
    )

    mavros_pkg = get_package_share_directory('mavros')
    mavros_launch = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(
            os.path.join(mavros_pkg, 'launch', 'apm.launch')
        ),
        launch_arguments={
            "fcu_url": LaunchConfiguration("fcu_url"),
            # Explicit: our own "namespace" arg would otherwise leak into apm.launch's arg of
            # the same name (-> /pinchy/pinchy/...).
            "namespace": "mavros",
        }.items(),
    )
    # mavros_node links its router and UAS over the absolute topics /uas1/mavlink_source and
    # /uas1/mavlink_sink (hard-coded in the mavros_node container). Another robot's mavros on
    # the same ROS domain would share them and exchange MAVLink with ours, so remap both into
    # our namespace (a remap applies to every node in the mavros process).
    def mavros_actions(context):
        uas = "/" + LaunchConfiguration("namespace").perform(context) + "/uas1"
        return [SetRemap("/uas1/mavlink_source", uas + "/mavlink_source"),
                SetRemap("/uas1/mavlink_sink", uas + "/mavlink_sink"),
                mavros_launch]

    mavros_group = GroupAction([OpaqueFunction(function=mavros_actions)])

    # --- Nucleus nodes ---
    nucleus_node = Node(
        package='nucleus_driver_ros2',
        executable='nucleus_node',
        name='nucleus_node',
        output='screen',
        emulate_tty=True,
    )

    connect_tcp = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='nucleus_driver_ros2',
                executable='connect_tcp',
                name='nucleus_connect',
                # Timers fire after the namespace group below has ended: set it here.
                namespace=["/", LaunchConfiguration("namespace")],
                arguments=[LaunchConfiguration('dvl_ip'), 'nortek'],
                output='screen',
                emulate_tty=True,
            )
        ]
    )

    nucleus_start = TimerAction(
        period=6.0,
        actions=[
            Node(
                package='nucleus_driver_ros2',
                executable='start',
                name='nucleus_start',
                namespace=["/", LaunchConfiguration("namespace")],
                output='screen',
                emulate_tty=True,
            )
        ]
    )

    # The bridges' default topics are absolute (/nucleus_node/..., /dvl/...); make them
    # relative so they land in the namespace.
    brov_dvl_bridge = Node(
        package='nucleus_driver_ros2',
        executable='brov_dvl_bridge',
        name='brov_dvl_bridge',
        output='screen',
        emulate_tty=True,
        parameters=[{'input_topic': 'nucleus_node/bottom_track_packets'}],
        remappings=[('/dvl/velocity', 'dvl/velocity')],
    )

    brov_imu_bridge = Node(
        package='nucleus_driver_ros2',
        executable='brov_imu_bridge',
        name='brov_imu_bridge',
        output='screen',
        emulate_tty=True,
        parameters=[{'input_topic': 'nucleus_node/imu_packets', 'output_topic': 'dvl/imu'}],
    )

    return LaunchDescription([
        namespace_arg,
        fcu_url_arg,
        dvl_ip_arg,
        GroupAction([
            PushRosNamespace(LaunchConfiguration("namespace")),
            mavros_group,
            # sonar_launch,
            nucleus_node,
            connect_tcp,
            nucleus_start,
            brov_dvl_bridge,
            brov_imu_bridge,
        ]),
    ])