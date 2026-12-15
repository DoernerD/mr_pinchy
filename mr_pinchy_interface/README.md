# mr_pinchy_interface

Control, estimation, sonar filtering and bag tools for mr_pinchy (BlueROV2 Heavy with a Nucleus
DVL and a Water Linked 3D-15 sonar). World frames are z-down, the body frame
`mr_pinchy/base_link_ekf` is FRD.

## Layout

| Folder | Content | Executables |
|---|---|---|
| `mr_pinchy_interface/control/` | velocity PID to ArduSub sticks, 2d and 3d mode (`low_level_twist_controller.py`), waypoint MPC (`waypoint_mpc.py`) | `low_level_twist_controller`, `brov_ctrl_waypoint_twist` |
| `mr_pinchy_interface/estimation/` | Nucleus AHRS and depth for robot_localization (`dvl_ahrs_bridge.py`), mocap EKF (`mocap_ekf.py`) | `dvl_ahrs_bridge`, `brov_odom_ekf` |
| `mr_pinchy_interface/sonar/` | sonar cloud denoising and cropping | `sonar_filter` |
| `mr_pinchy_interface/safety/` | CBF safety filter on DVL, gyro and sonar points (`safety_filter.py`, math in `safety_filter_core.py`) | `safety_filter` |
| `mr_pinchy_interface/bag_tools/` | checking, cutting, reporting and replaying bags | `check_bag`, `bag_cut`, `bag_report`, `bag_video`, `bag_viz`, `marker_recolor` |
| `mr_pinchy_interface/figures/` | scripts and outputs of the June 2026 figures | `overlay_rviz` |
| `mr_pinchy_interface/utils.py` | quaternion and message helpers shared by the nodes | |
| `config/`, `launch/`, `rviz/`, `urdf/` | EKF config, launch files, RViz configs, robot and tank models | |
| `doc/` | `safety_filter.md`, `ardusub_mixer.md` | |

## Launch files

| Launch file | Stack |
|---|---|
| `bringup.launch.py` | sensors and mavros, namespace `/pinchy` |
| `teleop_dvl.launch.py` | joystick teleop on DVL odometry (no mocap); the safety filter runs from `phd_cbf_ws` |
| `waypoint_dvl.launch.py` | the same stack with the waypoint MPC instead of the joystick |
| `teleop_mocap.launch.py` | joystick teleop on mocap odometry (root namespace, `brov_odom_ekf`) |
| `teleop_dvl_safety.launch.py` | joystick teleop with this package's safety filter: DVL, gyro and sonar only, no localization |
| `view_bag.launch.py` | replay a `/pinchy` bag in RViz on ROS domain 77 |
| `view_bag_mocap.launch.py` | RViz view for mocap-era bags |
| `overlay_rviz.launch.py` | trajectory overlay on a still image, for the figures |

Names follow `<what>_<localization>`. `teleop_dvl` and `waypoint_dvl` take `ctrl_mode:=2d` (default, ArduSub in
ALT_HOLD) or `ctrl_mode:=3d` (ArduSub in STABILIZE) for the low-level twist controller.

The DVL stack signal path:

    joystick or waypoint MPC -> cmd_vel_ref -> safety filter -> cmd_vel -> low_level_twist_controller -> mavros

## Build and test

```bash
cd ~/workspace/underwater_ws
source venv/bin/activate && source /opt/ros/humble/setup.zsh
venv/bin/python -m colcon build --base-paths src --packages-select mr_pinchy_interface --symlink-install
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src/mr_pinchy/mr_pinchy_interface:$PYTHONPATH \
    venv/bin/python -m pytest src/mr_pinchy/mr_pinchy_interface/test
```

The code before the December 2026 cleanup (wrench controllers, their docs) is at the git tag `pre-cleanup`.
