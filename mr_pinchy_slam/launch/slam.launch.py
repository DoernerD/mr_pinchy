"""Sonar SLAM: odom.launch.py + sonar denoiser + RTAB-Map (+ RViz).

    ros2 launch mr_pinchy_slam slam.launch.py                      # mapping, fresh database
    ros2 launch mr_pinchy_slam slam.launch.py delete_db_on_start:=false   # continue the map
    ros2 launch mr_pinchy_slam slam.launch.py localization:=true   # localize in the saved map only

Requires: sudo apt install ros-humble-rtabmap-slam  (ros-humble-rtabmap-viz optional)

TF tree:  map -> odom -> mr_pinchy/base_link_ekf -> {flu, sonar, dvl}
map/odom are NED (z down). map -> map_enu and odom -> odom_enu are z-up copies for
RViz, published as children so they never conflict with the lab's own `mocap -> map`.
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

SONAR_FRAME = "mr_pinchy/sonar_link_ekf"


def generate_launch_description() -> LaunchDescription:
    pkg = get_package_share_directory("mr_pinchy_slam")
    args = [
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("database_path", default_value="~/.ros/mr_pinchy_sonar.db"),
        DeclareLaunchArgument("delete_db_on_start", default_value="true"),
        DeclareLaunchArgument("localization", default_value="false",
                              description="Only localize in the existing database"),
        DeclareLaunchArgument("cloud_topic", default_value="/sonar_filter/point_cloud"),
        DeclareLaunchArgument("start_sonar_filter", default_value="true",
                              description="Run sonar_filter as a denoiser for cloud_topic"),
        DeclareLaunchArgument("sonar_max_range", default_value="4.0"),
        DeclareLaunchArgument("legacy_sonar_frame", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
    ]
    cfg = LaunchConfiguration
    use_sim_time = {"use_sim_time": cfg("use_sim_time")}

    odom = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, "launch", "odom.launch.py")),
        launch_arguments={"use_sim_time": cfg("use_sim_time"),
                          "legacy_sonar_frame": cfg("legacy_sonar_frame")}.items(),
    )

    # Denoiser only (same setup as teleop_dvl_safety): map == sonar frame, no tank box.
    sonar_filter = Node(
        package="mr_pinchy_interface",
        executable="sonar_filter",
        name="sonar_filter",
        output="screen",
        condition=IfCondition(cfg("start_sonar_filter")),
        parameters=[use_sim_time, {
            "map_frame": SONAR_FRAME,
            "tank_x_min": -100.0, "tank_x_max": 100.0,
            "tank_y_min": -100.0, "tank_y_max": 100.0,
            "tank_z_min": -100.0, "tank_z_max": 100.0,
            "wall_margin": 0.0,
            "sphere_radius": cfg("sonar_max_range"),
        }],
    )

    localization = cfg("localization")
    rtabmap = Node(
        package="rtabmap_slam",
        executable="rtabmap",
        name="rtabmap",
        namespace="rtabmap",
        output="screen",
        parameters=[os.path.join(pkg, "config", "rtabmap.yaml"), use_sim_time, {
            "database_path": cfg("database_path"),
            # RTAB-Map wants its own parameters as strings, hence value_type=str.
            "Mem/IncrementalMemory": ParameterValue(
                PythonExpression(["'false' if '", localization, "' == 'true' else 'true'"]), value_type=str),
            "Mem/InitWMWithAllNodes": ParameterValue(
                PythonExpression(["'true' if '", localization, "' == 'true' else 'false'"]), value_type=str),
        }],
        remappings=[("scan_cloud", cfg("cloud_topic"))],
        arguments=[PythonExpression(["'-d' if '", cfg("delete_db_on_start"), "' == 'true' and '", localization, "' != 'true' else ''"])],
    )

    # z-up view frame for RViz, a child of map (NED <-> ENU swap, self-inverse).
    map_enu = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_tf_map_enu",
        arguments=["--qx", "0.7071068", "--qy", "0.7071068", "--qz", "0", "--qw", "0",
                   "--frame-id", "map", "--child-frame-id", "map_enu"],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        condition=IfCondition(cfg("rviz")),
        arguments=["-d", os.path.join(pkg, "rviz", "slam.rviz")],
        parameters=[use_sim_time],
    )

    return LaunchDescription([*args, odom, sonar_filter, rtabmap, map_enu, rviz])
