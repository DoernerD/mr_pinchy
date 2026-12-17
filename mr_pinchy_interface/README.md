# mr_pinchy_interface

Control, estimation, sonar filtering and bag tools for mr_pinchy (BlueROV2 Heavy with a Nucleus
DVL and a Water Linked 3D-15 sonar). World frames are z-down, the body frame
`mr_pinchy/base_link_ekf` is FRD.

## Layout

| Folder | Content | Executables |
|---|---|---|
| `mr_pinchy_interface/control/` | velocity PID to ArduSub sticks, 2d and 3d mode (`low_level_twist_controller.py`), waypoint MPC (`waypoint_mpc.py`), trajectory tracker (`trajectory_tracker.py`, shapes and tracking law in `trajectory.py`), open-loop stick steps for identification (`stick_step_test.py`) | `low_level_twist_controller`, `brov_ctrl_waypoint_twist`, `trajectory_tracker`, `stick_step_test` |
| `mr_pinchy_interface/estimation/` | Nucleus AHRS and depth for robot_localization (`dvl_ahrs_bridge.py`), mocap pose gate for robot_localization (`mocap_bridge.py`), old custom mocap EKF (`mocap_ekf.py`) | `dvl_ahrs_bridge`, `mocap_bridge`, `brov_odom_ekf` |
| `mr_pinchy_interface/sonar/` | sonar cloud denoising and cropping | `sonar_filter` |
| `mr_pinchy_interface/safety/` | CBF safety filter on DVL, gyro and sonar points (`safety_filter.py`, math in `safety_filter_core.py`) | `safety_filter` |
| `mr_pinchy_interface/bag_tools/` | checking, cutting, reporting and replaying bags | `check_bag`, `bag_cut`, `bag_report`, `track_report`, `step_fit`, `bag_video`, `bag_viz`, `marker_recolor` |
| `mr_pinchy_interface/figures/` | scripts and outputs of the June 2026 figures | `overlay_rviz` |
| `mr_pinchy_interface/utils.py` | quaternion and message helpers shared by the nodes | |
| `config/`, `launch/`, `rviz/`, `urdf/` | EKF config, launch files, RViz configs, robot and tank models | |
| `doc/` | `safety_filter.md`, `ardusub_mixer.md` | |

## Launch files

| Launch file | Stack |
|---|---|
| `bringup.launch.py` | sensors and mavros, namespace `/pinchy` |
| `teleop_dvl.launch.py` | joystick teleop on DVL odometry; the safety filter runs from `phd_cbf_ws`. `mocap:=true` adds `mocap_bridge` and a second EKF (`config/ekf_mocap.yaml`) that publishes `odometry/mocap` and the TF `mocap -> mr_pinchy/odom` |
| `estimation_mocap.launch.py` | estimation only, for checking mocap + DVL + gyro fusion in RViz: both EKFs and `mocap_bridge`, no joystick and no controller |
| `waypoint_dvl.launch.py` | the same stack with the waypoint MPC instead of the joystick |
| `track_dvl.launch.py` | the same stack with the trajectory tracker (`shape:=hold`, `line`, `square` or `eight`; `heading:=fixed` or `path`); LB starts and stops a run, the sticks drive in between; no safety filter. `mocap:=true` tracks on `odometry/mocap`; `speed`, `accel`, `size` set the run; score a bag with `track_report <bag>` (`--mocap` for a run tracked on mocap) |
| `step_test_dvl.launch.py` | open-loop stick steps (LB starts) to identify the stick-to-velocity response; fit with `step_fit` |
| `teleop_mocap.launch.py` | old mocap stack: joystick teleop on mocap odometry (root namespace, `brov_odom_ekf`) |
| `teleop_dvl_safety.launch.py` | joystick teleop with this package's safety filter: DVL, gyro and sonar only, no localization |
| `view_bag.launch.py` | replay a `/pinchy` bag in RViz on ROS domain 77 |
| `view_bag_mocap.launch.py` | RViz view for mocap-era bags |
| `overlay_rviz.launch.py` | trajectory overlay on a still image, for the figures |

Names follow `<what>_<localization>`. `teleop_dvl`, `waypoint_dvl` and `track_dvl` take `ctrl_mode:=2d` (default, ArduSub in
ALT_HOLD) or `ctrl_mode:=3d` (ArduSub in STABILIZE) for the low-level twist controller. In `2d` the heave command is passed
to ArduSub as a climb-rate request; ArduSub holds the depth.

The velocity loop was identified at ArduSub pilot gain 0.25 (`JS_GAIN_DEFAULT`), where surge tops out near 0.22 m/s.
With a higher gain on the vehicle, pass the same value as `pilot_gain:=` and the controller rescales its sticks.

The DVL stack signal path:

    joystick or waypoint MPC -> cmd_vel_ref -> safety filter -> cmd_vel -> low_level_twist_controller -> mavros
    trajectory tracker --------------------------------------> cmd_vel

## Build and test

```bash
cd ~/workspace/underwater_ws
source venv/bin/activate && source /opt/ros/humble/setup.zsh
venv/bin/python -m colcon build --base-paths src --packages-select mr_pinchy_interface --symlink-install
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src/mr_pinchy/mr_pinchy_interface:$PYTHONPATH \
    venv/bin/python -m pytest src/mr_pinchy/mr_pinchy_interface/test
```

The code before the December 2026 cleanup (wrench controllers, their docs) is at the git tag `pre-cleanup`.
