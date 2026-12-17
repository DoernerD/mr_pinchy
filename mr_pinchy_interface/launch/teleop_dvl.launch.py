"""Teleop stack like teleop_mocap.launch.py, with DVL odometry instead of mocap.

    joystick --> cmd_vel_ref --> safety_filter (phd_cbf_ws) --> cmd_vel --> low_level_twist_controller --> mavros

Everything runs in the robot namespace (default /pinchy, arg `namespace`), like
bringup.launch.py: /pinchy/cmd_vel_ref, /pinchy/odometry/filtered, /pinchy/mavros/...
TF stays global; robot frames carry the mr_pinchy/ prefix.

Estimator: robot_localization on the Nucleus DVL (bottom-track velocity, gyro, AHRS
attitude, pressure depth; config/ekf_dvl.yaml) -> odometry/filtered and
mr_pinchy/odom -> mr_pinchy/base_link_ekf. mr_pinchy/odom is the start frame:
x = y = yaw = 0 where the robot is at launch, z = pressure depth.

Start procedure: drive the robot (QGC manual mode) to the start pose, hold still, launch.
Default start pose: tank mid-width, 2 m from the x = 0 end, facing the x = 9 end
(args start_x/start_y/start_yaw/depth_offset). The static mocap -> mr_pinchy/odom
transform puts odom there, so the tank model, "map", the DSP map and colav_real line up.

mocap:=true adds the mocap: mocap_bridge and a second EKF (config/ekf_mocap.yaml) fuse the mocap
pose with the DVL and the gyro -> odometry/mocap, and publish mocap -> mr_pinchy/odom from the
measurement, so the start pose args are not used. odometry/filtered stays the DVL-only estimate.
The tank is for RViz only: CBF obstacles come from the sonar cloud alone (sonar_filter
only height-crops the floor and surface) and the low-level twist controller's tank check is off.
The low-level twist controller sends neutral sticks unless ArduSub is in ALT_HOLD (ctrl_mode:=2d,
default) or STABILIZE (ctrl_mode:=3d).

Safety filter, second terminal (phd_cbf_ws env):
    ros2 launch phd_bcbf start_real_pinchy.launch.py cbf_obstacle_source:=particle
    (cbf_obstacle_source:=raw_pc for the baseline)

Bag replay: drivers:=false skips the sonar driver and the joystick; rviz:=false skips RViz.
joystick:=false leaves out the joystick and teleop (waypoint_dvl.launch.py uses
that and adds the waypoint controller as the source of cmd_vel_ref).
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

PKG = "mr_pinchy_interface"
ODOM_FRAME = "mr_pinchy/odom"
BASE = "mr_pinchy/base_link_ekf"
SONAR_FRAME = "mr_pinchy/sonar_link_ekf"


def static_tf(parent: str, child: str, xyz=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0)) -> Node:
    x, y, z = xyz
    qx, qy, qz, qw = quat
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_tf_" + child.split("/")[-1],
        arguments=[
            "--x", str(x), "--y", str(y), "--z", str(z),
            "--qx", str(qx), "--qy", str(qy), "--qz", str(qz), "--qw", str(qw),
            "--frame-id", parent, "--child-frame-id", child,
        ],
    )


def generate_launch_description() -> LaunchDescription:
    # --- Arguments ---------------------------------------------------------------
    # Start pose in the mocap (tank) frame: x along the length (0..9 m), y across
    # (-2.5..2.5 m), z down; z_mocap = pressure depth - depth_offset.
    args = [
        DeclareLaunchArgument("namespace", default_value="pinchy", description="ROS namespace of this robot"),
        DeclareLaunchArgument("start_x", default_value="2.0", description="Start x in mocap frame (m)"),
        DeclareLaunchArgument("start_y", default_value="0.0", description="Start y in mocap frame (m)"),
        DeclareLaunchArgument("start_yaw", default_value="0.0", description="Start heading in mocap frame (rad)"),
        DeclareLaunchArgument("depth_offset", default_value="0.95",
                              description="Nucleus depth minus mocap z (m), ~0.95 in June 2026 bags"),
        DeclareLaunchArgument("drivers", default_value="true", description="Start the sonar driver and the joystick"),
        DeclareLaunchArgument("joystick", default_value="true",
                              description="Joystick + teleop publish cmd_vel_ref (false: something else does)"),
        DeclareLaunchArgument("low_level", default_value="true",
                              description="Start low_level_twist_controller (false: something else sends the sticks)"),
        DeclareLaunchArgument("ctrl_mode", default_value="2d",
                              description="Low-level twist controller: 2d = surge/sway/yaw, ArduSub in ALT_HOLD; "
                                          "3d = also heave, ArduSub in STABILIZE"),
        DeclareLaunchArgument("pilot_gain", default_value="0.25",
                              description="ArduSub pilot gain (JS_GAIN_DEFAULT) on the vehicle; above 0.25 the "
                                          "low-level twist controller has more thrust to use"),
        DeclareLaunchArgument("mocap", default_value="false",
                              description="Fuse the mocap pose in a second EKF (config/ekf_mocap.yaml): it publishes "
                                          "mocap -> mr_pinchy/odom, in place of the static start pose, and odometry/mocap"),
        DeclareLaunchArgument("rviz", default_value="true", description="Start RViz"),
        DeclareLaunchArgument("rviz_config", description="Absolute path to RViz config file",
                              default_value=PathJoinSubstitution([FindPackageShare(PKG), "rviz", "ctrl_dvl.rviz"])),
        DeclareLaunchArgument("use_sim_time", default_value="false", description="Use simulation clock"),
    ]
    use_sim_time = {"use_sim_time": LaunchConfiguration("use_sim_time")}
    drivers = IfCondition(LaunchConfiguration("drivers"))
    joystick = IfCondition(LaunchConfiguration("joystick"))
    joy_device = IfCondition(PythonExpression(
        ["'", LaunchConfiguration("drivers"), "' == 'true' and '", LaunchConfiguration("joystick"), "' == 'true'"]))

    # --- Frames (TF is global: /tf, /tf_static) ------------------------------------------
    # tank_base -> mocap -> map: the lab's values (identical if the lab also publishes them).
    # mocap -> mr_pinchy/odom: the start pose. mr_pinchy/odom -> BASE: the EKF.
    # BASE -> FLU / sonar / DVL: same numbers as brov_odom_ekf.
    mocap_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_tf_odom",
        arguments=[
            "--x", LaunchConfiguration("start_x"), "--y", LaunchConfiguration("start_y"),
            "--z", ["-", LaunchConfiguration("depth_offset")], "--yaw", LaunchConfiguration("start_yaw"),
            "--frame-id", "mocap", "--child-frame-id", ODOM_FRAME,
        ],
        condition=UnlessCondition(LaunchConfiguration("mocap")),
    )
    frames = [
        static_tf("tank_base", "mocap", (0.0, 0.0, 2.8), (1.0, 0.0, 0.0, 0.0)),
        static_tf("mocap", "map", quat=(0.7071068, 0.7071068, 0.0, 0.0)),
        mocap_to_odom,
        static_tf(BASE, "mr_pinchy/base_link_ekf_flu", quat=(1.0, 0.0, 0.0, 0.0)),
        static_tf(BASE, SONAR_FRAME, (0.220, 0.0, -0.160), (0.0, -0.259, 0.0, 0.966)),
        static_tf(BASE, "mr_pinchy/dvl_link", (0.002, -0.106, 0.141)),
    ]

    # --- Estimator -----------------------------------------------------------------
    # Nucleus AHRS packet -> dvl/ahrs (attitude, yaw from the start heading) + dvl/depth.
    dvl_ahrs_bridge = Node(
        package=PKG, executable="dvl_ahrs_bridge", name="dvl_ahrs_bridge", output="screen",
        parameters=[use_sim_time, {"zero_initial_yaw": True}],
    )
    ekf = Node(
        package="robot_localization", executable="ekf_node", name="ekf_dvl", output="screen",
        parameters=[PathJoinSubstitution([FindPackageShare(PKG), "config", "ekf_dvl.yaml"]), use_sim_time],
    )

    # With mocap:=true: mocap pose without its bad samples -> mocap/pose, and a second EKF that
    # fuses it with the DVL and the gyro -> odometry/mocap and mocap -> mr_pinchy/odom.
    mocap = IfCondition(LaunchConfiguration("mocap"))
    mocap_bridge = Node(
        package=PKG, executable="mocap_bridge", name="mocap_bridge", output="screen",
        parameters=[use_sim_time], condition=mocap,
    )
    ekf_mocap = Node(
        package="robot_localization", executable="ekf_node", name="ekf_mocap", output="screen",
        parameters=[PathJoinSubstitution([FindPackageShare(PKG), "config", "ekf_mocap.yaml"]), use_sim_time],
        remappings=[("odometry/filtered", "odometry/mocap"), ("set_pose", "ekf_mocap/set_pose")],
        condition=mocap,
    )

    # --- Sonar and control -----------------------------------------------------------
    # namespace:='' explicitly: the sonar launch has its own "namespace" arg, and ours would
    # leak into it (-> /pinchy/pinchy/sonar_node). The group below already pushes /pinchy.
    sonar_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("waterlinked_sonar_3d15"), "launch", "sonar_3d15.launch.py")),
        launch_arguments={"namespace": ""}.items(),
        condition=drivers,
    )
    # Height cut only (map is z-up; floor at z = -2.8, surface at ~0.2): keep points with
    # z in [-3.0 + 0.8, 1.0 - 0.8] = [-2.2, 0.2], the same band as the mocap setup. Height
    # comes from pressure depth + AHRS attitude, so it does not drift. x/y are unbounded:
    # walls stay in the cloud as obstacles.
    sonar_filter = Node(
        package=PKG, executable="sonar_filter", name="sonar_filter", output="screen",
        parameters=[use_sim_time, {
            "map_frame": "map",
            "tank_x_min": -100.0, "tank_x_max": 100.0,
            "tank_y_min": -100.0, "tank_y_max": 100.0,
            "tank_z_min": -3.0, "tank_z_max": 1.0,
            "wall_margin": 0.8,
        }],
    )
    low_level_twist_controller = Node(
        package=PKG, executable="low_level_twist_controller", name="low_level_twist_controller", output="screen",
        parameters=[use_sim_time, {
            "mode": LaunchConfiguration("ctrl_mode"),
            "pilot_gain": ParameterValue(LaunchConfiguration("pilot_gain"), value_type=float),
            "cmd_topic": "cmd_vel",
            "odom_topic": "odometry/filtered",
            "state_topic": "mavros/state",
            "manual_control_topic": "mavros/manual_control/send",
            "enable_tank_check": False,
        }],
        condition=IfCondition(LaunchConfiguration("low_level")),
    )

    # --- Teleop ------------------------------------------------------------------
    joy_node = Node(
        package="joy", executable="joy_node", name="joy_node",
        parameters=[{"deadzone": 0.05, "autorepeat_rate": 20.0}],
        condition=joy_device,
    )
    # teleop publishes the relative "cmd_vel"; remap it to the safety filter's INPUT, so the
    # joystick never reaches the low-level twist controller directly.
    teleop_node = Node(
        package="teleop_twist_joy", executable="teleop_node", name="teleop_twist_joy",
        parameters=[{
            "axis_linear.x": 1, "scale_linear.x": 0.2, "scale_linear_turbo.x": 0.6,   # surge, left stick Y
            "axis_linear.y": 0, "scale_linear.y": 0.2,                                 # sway, left stick X
            "axis_linear.z": 4, "scale_linear.z": 0.2,                                 # heave, right stick Y
            "axis_angular.yaw": 3, "scale_angular.yaw": 0.3,                           # yaw, right stick X
            "enable_button": 4, "require_enable_button": True,                         # deadman on LB
            "publish_stamped_twist": True,
            "frame": "mr_pinchy/base_link_ekf_flu",
        }],
        remappings=[("cmd_vel", "cmd_vel_ref")],
        condition=joystick,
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
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    return LaunchDescription([
        *args,
        GroupAction([
            PushRosNamespace(LaunchConfiguration("namespace")),
            *frames,
            dvl_ahrs_bridge,
            ekf,
            mocap_bridge,
            ekf_mocap,
            sonar_launch,
            sonar_filter,
            low_level_twist_controller,
            joy_node,
            teleop_node,
            tank_state_pub,
            rviz_node,
        ]),
    ])
