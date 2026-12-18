#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory
import os
import xacro
from launch.launch_description_sources import (
    AnyLaunchDescriptionSource,
    PythonLaunchDescriptionSource,
)
from launch.actions import IncludeLaunchDescription

def generate_launch_description() -> LaunchDescription:

    fcu_url_arg = DeclareLaunchArgument(
        "fcu_url",
        default_value="udp-b://0.0.0.0:14550@14550",
        description="MAVROS FCU connection URL",
    )
    tgt_system_arg = DeclareLaunchArgument(
        "tgt_system",
        default_value="1",
        description="MAVLink system ID of the vehicle (its SYSID_THISMAV)",
    )

    # mavros talking to the real ArduSub
    mavros_launch = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("mavros"), "launch", "apm.launch"
            )
        ),
        launch_arguments={
            "fcu_url": LaunchConfiguration("fcu_url"),
            "tgt_system": LaunchConfiguration("tgt_system"),
            # apm.launch may default to no namespace; our nodes use /mavros/...
            "namespace": "mavros",
        }.items(),
    )

    # Battery alarm: beeps and speaks when the voltage stays below the threshold
    # or mavros stops reporting it. Reads /mavros/battery, so it always follows
    # the vehicle chosen with tgt_system. In the OrbStack VM it plays on the Mac.
    battery_alarm_arg = DeclareLaunchArgument(
        "battery_alarm",
        default_value="true",
        description="Start the low-battery alarm (battery_alarm_node)",
    )
    battery_alarm_threshold_arg = DeclareLaunchArgument(
        "battery_alarm_threshold",
        default_value="13.0",
        description="Battery alarm threshold [V]",
    )
    battery_alarm_node = Node(
        package="mr_pinchy_interface",
        executable="battery_alarm_node",
        name="battery_alarm",
        output="screen",
        parameters=[{
            "battery_topic": "/mavros/battery",
            "threshold": ParameterValue(
                LaunchConfiguration("battery_alarm_threshold"), value_type=float),
        }],
        condition=IfCondition(LaunchConfiguration("battery_alarm")),
    )

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use simulation clock",
    ) 
    
    use_sim_time = {"use_sim_time": LaunchConfiguration("use_sim_time")}

    # static FRD -> FLU twin of the real pinchy base link.
    hitl_node = Node(
        package="mr_pinchy_interface",
        executable="bluerov2_hitl",
        name="bluerov2_hitl",
        output="screen",
        parameters=[
            {
                "parent_frame": "mr_pinchy/base_link",
                "child_frame": "mr_pinchy/base_link_ekf_flu",
            },
            use_sim_time,
        ],
    )

    # Who drives when nobody is on the joystick.
    #   wp_ctrl:  bluerov2_wp_ctrl, started here; it shares cmd_topic with teleop.
    #   external: a controller started separately that publishes RC overrides
    #             itself (mr_pinchy_mpc). bluerov2_wp_ctrl is left out (it streams
    #             zero twists when idle) and bluerov2_vel_rc goes silent unless the
    #             deadman is held, so the RC override topic has one owner at a time.
    #             The external controller must go silent while the deadman is held.
    controller_arg = DeclareLaunchArgument(
        'controller',
        default_value='wp_ctrl',
        choices=['wp_ctrl', 'external'],
        description='wp_ctrl: start bluerov2_wp_ctrl; '
                    'external: leave the RC override topic to e.g. mr_pinchy_mpc '
                    'unless the joystick deadman is held',
    )

    # Controller nodes

    # keyboard_teleop_node = Node(
    #     package="mr_pinchy_interface",
    #     executable="bluerov2_keyboard_teleop",
    #     name="bluerov2_keyboard_teleop",
    #     output="screen",
    #     parameters=[use_sim_time],
    # )

    # Which mavros the velocity backend writes its RC override to. The SITL and
    # the real vehicle each have their own mavros namespace, so rc_topic is the knob
    # that decides which of the two the twist on cmd_topic actually drives.
    bluerov2_vel_rc_node = Node(
        package="mr_pinchy_interface",
        executable="bluerov2_vel_rc",
        name="bluerov2_vel_rc_node_real",
        output="screen",
        parameters=[{"rc_topic": "/mavros/rc/override", # Real vehicle
                     "cmd_topic": "/real/mr_pinchy/cmd_vel",
                     # FRD, because bluerov2_wp_ctrl publishes in
                     # mr_pinchy/base_link here. This is the whole reason the
                     # teleop scales below are negated -- flip one, flip both.
                     "input_is_flu": False,
                     "release_when_idle": ParameterValue(PythonExpression(
                         ["'", LaunchConfiguration("controller"), "' == 'external'"]),
                         value_type=bool)}],
    )
   
    # Where /joy comes from, same switch as bluerov2_sim_bringup.launch.py.
    # OrbStack cannot pass the Mac's gamepad through to the VM, so by default
    # joy_udp_bridge publishes /joy from the stream sent by
    # tools/joy_bridge_mac.py on the Mac (same Joy layout as joy_node).
    # joy_source:=device uses joy_node with a pad plugged into this machine.
    joy_source_arg = DeclareLaunchArgument(
        'joy_source',
        default_value='mac_udp',
        choices=['mac_udp', 'device'],
        description='mac_udp: joy_udp_bridge fed by tools/joy_bridge_mac.py; '
                    'device: joy_node reading a local /dev/input gamepad',
    )

    joy_node_real = Node(package='joy', executable='joy_node', name='joy_node_real',
            parameters=[{
                'deadzone': 0.05,
                'autorepeat_rate': 20.0}],
            condition=LaunchConfigurationEquals('joy_source', 'device'),
    )

    joy_udp_bridge_real = Node(package='mr_pinchy_interface', executable='joy_udp_bridge',
            name='joy_udp_bridge',
            output='screen',
            parameters=[{
                'port': 9876,
                'deadzone': 0.05,
                'timeout_sec': 0.5}],
            condition=LaunchConfigurationEquals('joy_source', 'mac_udp'),
    )
    
    # NOTE — THE SIGNS BELOW DIFFER FROM bluerov2_sim_bringup.launch.py ON PURPOSE.
    # Keep the two in sync by hand: same axes, same magnitudes, inverted signs.
    #
    # teleop_twist_joy always emits REP-103 FLU (+y left, +z up, +yaw CCW); it has
    # no sim/real switch. bluerov2_vel_rc, though, interprets the whole cmd_topic
    # with ONE convention (input_is_flu), and on the real vehicle that has to be
    # FRD, because bluerov2_wp_ctrl publishes in mr_pinchy/base_link (FRD) here.
    # So teleop is made to speak FRD instead, by negating the three axes where
    # FLU and FRD disagree -- sway, heave and yaw. Surge is the same in both.
    #
    # Verified equivalent to the sim path: for every stick, negated scales through
    # vel_rc's FRD branch give byte-identical RC output to the sim scales through
    # its FLU branch. If you change input_is_flu on the node above, these signs
    # must flip back with it.
    #
    # Turbo: only scale_linear_turbo.x is set, and surge is not negated, so no
    # turbo scale needs inverting today. Add turbo on y/z/yaw and it will.
    teleop_node_real = Node(package='teleop_twist_joy', executable='teleop_node',
        name='teleop_twist_joy_node_real',
        parameters=[{
            # Surge — left stick Y (axis 1: up = +1 → forward). FLU == FRD here.
            'axis_linear.x':  1,  'scale_linear.x':  0.2,
            'scale_linear_turbo.x': 0.6,

            # Sway — left stick X (axis 0: left = +1). NEGATED: +y is left in FLU,
            # right in FRD.
            'axis_linear.y':  0,  'scale_linear.y':  -0.2,

            # Heave — right stick Y (axis 4: up = +1). NEGATED: +z is up in FLU,
            # down in FRD.
            'axis_linear.z':  4,  'scale_linear.z':  -0.2,

            # Yaw — right stick X (axis 3: left = +1). NEGATED: +yaw is CCW in
            # FLU (REP-103), CW in FRD.
            'axis_angular.yaw': 3, 'scale_angular.yaw': -0.3,

            # Deadman on RB. Must match teleop_enable_button in the wp_ctrl
            # config, which yields cmd_topic (and cancels its goal) while held.
            'enable_button': 5,
            'require_enable_button': True,
            'publish_stamped_twist': True,
            # FRD frame, matching the negated scales above.
            'frame': 'mr_pinchy/base_link',
        }],
        remappings=[('/cmd_vel', '/real/mr_pinchy/cmd_vel')]
    )

    default_config_waypoint = os.path.join(
        get_package_share_directory("mr_pinchy_interface"),
        "config",
        "bluerov2_wp_ctrl.yaml",
    )
    config_arg_waypoint = DeclareLaunchArgument(
        "config_file_waypoint",
        default_value=default_config_waypoint,
        description="YAML file with bluerov2_wp_ctrl node parameters",
    )

    waypoint_controller_node = Node(
        package="mr_pinchy_interface",
        executable="bluerov2_wp_ctrl",
        name="bluerov2_wp_ctrl_real",
        output="screen",
        parameters=[LaunchConfiguration("config_file_waypoint"), 
                    {"odom_topic": "/mocap/mr_pinchy/odom",
                     "cmd_topic": "/real/mr_pinchy/cmd_vel",
                     "base_link_frame": "mr_pinchy/base_link"},
                    use_sim_time],
        condition=LaunchConfigurationEquals("controller", "wp_ctrl"),
    )
    return LaunchDescription(
        [
            use_sim_time_arg,
            fcu_url_arg,
            tgt_system_arg,
            # Arguments first: nodes below read them as they are processed.
            controller_arg,
            joy_source_arg,
            mavros_launch,
            battery_alarm_arg,
            battery_alarm_threshold_arg,
            battery_alarm_node,
            hitl_node,
            bluerov2_vel_rc_node,
            joy_node_real,
            joy_udp_bridge_real,
            teleop_node_real,
            config_arg_waypoint,
            waypoint_controller_node,
            # keyboard_teleop_node,
        ]
    )

