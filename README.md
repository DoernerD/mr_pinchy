# Basics
Once the vehicle is on, you can access Blueos here http://192.168.32.110/
Then start cockpit and you're good to drive.

# Mavros interface for uplink control
Steps to setup the control of MrPinchy from ROS2.
Launch mavros and set the GCS to ROS:
```
ros2 launch mavros apm.launch fcu_url:=udp-b://0.0.0.0:14550@14550
ros2 param set /mavros/param SYSID_MYGCS 1
```
`SYSID_MYGCS` must equal the `tgt_system` mavros was launched with (default 1), because
mavros sends with that ID and ArduSub ignores RC overrides from any other. See
[Joystick control from a Mac + OrbStack VM](#joystick-control-from-a-mac--orbstack-vm).

If you want to drive again from Cockpit (browser), set it to 255.
Arm the vehicle:
```
ros2 service call /mavros/cmd/arming mavros_msgs/srv/CommandBool "{value: true}"
```
Run one of the interfaces in mr_pinchy_interface to map a controller output to mavros RC commands. I.e:
```
ros2 run mr_pinchy_interface bluerov2_keyboard_teleop
```

# Joystick control from a Mac + OrbStack VM

OrbStack cannot pass a USB or Bluetooth gamepad through to the VM, so `joy_node` never
sees it there. Two scripts carry it across instead:

```
gamepad -> joy_bridge_mac.py (Mac) -> UDP 9876 -> joy_udp_bridge (VM) -> /joy
        -> teleop_twist_joy -> /real/mr_pinchy/cmd_vel -> bluerov2_vel_rc -> /mavros/rc/override
```

## Setup (once, on the Mac)
```bash
python3 -m venv ~/.venvs/pinchy-joy
~/.venvs/pinchy-joy/bin/pip install pygame
```

## Run
1. In the VM, launch the real vehicle. This also starts `joy_udp_bridge`, so do not start it
   by hand as well. Use your vehicle's address and system ID:
   ```bash
   ros2 launch mr_pinchy_interface bluerov2_real_bringup.launch.py fcu_url:=udp://@192.168.32.210:14551 tgt_system:=2
   ```
2. In the VM, let ArduSub accept mavros. Use the same number as `tgt_system`:
   ```bash
   ros2 param set /mavros/param SYSID_MYGCS 2
   ```
   The value is stored on the vehicle. The `auto_mode` alias in `setup_env.sh` sets 1, so it
   only fits `tgt_system:=1`.
3. On the Mac, from this repository, start the sender:
   ```bash
   ~/.venvs/pinchy-joy/bin/python mr_pinchy_interface/tools/joy_bridge_mac.py --verbose
   ```
4. Arm, then hold **RB** (deadman) and move the sticks. Release RB to stop.

| Stick | Motion |
| --- | --- |
| Left, up/down | forward/back |
| Left, left/right | sway left/right |
| Right, up/down | heave up/down |
| Right, left/right | yaw left/right |

With a gamepad plugged directly into the ROS machine (native Linux), add
`joy_source:=device` to the launch command and skip the Mac script.

## Using the joystick alongside a controller
- **`bluerov2_wp_ctrl`** (started by the same launch file): safe to leave connected. While RB is
  held the controller publishes nothing and the pilot drives. Pressing RB also cancels the
  current goal, so after release it commands zero until a new goal arrives.
- **`mr_pinchy_mpc`**: it publishes straight to the RC override topic, so add
  `controller:=external` to the launch command and run the MPC with `teleop_enable_button: 5`.
  `bluerov2_wp_ctrl` is then not started, and `bluerov2_vel_rc` publishes only while RB is held
  (plus about 0.4 s of neutral after release), or holds neutral as long as no other node
  publishes RC overrides. Without `controller:=external` the two fight over
  the topic even when nobody touches the joystick. See the README of `mr_pinchy_mpc`.
- **Any other controller**: go silent while RB (`/joy` button 5) is held. Publish either
  `TwistStamped` on `/real/mr_pinchy/cmd_vel`, or RC overrides with `controller:=external`.

## Troubleshooting
| Symptom | Check |
| --- | --- |
| `/joy` is silent | Is the Mac script running, and does it print `controller connected`? |
| `/joy` works, `/mavros/rc/override` stays at 1500 | Hold RB. |
| `/mavros/rc/override` moves, the vehicle does not | Is it armed, and does `SYSID_MYGCS` equal `tgt_system`? |
| The vehicle disarms after about 3 s, log says `Lost manual control` | Nothing is sending RC overrides. Is `bluerov2_vel_rc` or the MPC running? |
| Cockpit no longer drives the vehicle | Set `SYSID_MYGCS` back to 255. |

# Video
## To stream the onboard USB cam into ROS2 in your uplink PC, run:
```
ros2 run gscam gscam_node \
  --ros-args \
  -p gscam_config:="udpsrc port=5600 ! application/x-rtp,payload=96 ! rtph264depay ! avdec_h264 ! videoconvert" \
  -p frame_id:=camera \
  -r __ns:=/mr_pinchy/main
```
## To stream the HD payload camera, run in Pinchy:
```
./mavlink-camera-manager-aarch64 --mavlink=udpout:0.0.0.0:14000 --verbose
```
You can then check the stream and camera controls in http://192.168.32.116:6020/

# MR Pinchy Twist Control Suite

ROS 2 Humble nodes for BlueROV velocity control, waypoint tracking, state
estimation, sonar filtering, and RViz visualization.

## Requirements

- ROS 2 Humble with MAVROS, `joy`, `teleop_twist_joy`, and
  `robot_state_publisher`
- `nucleus_driver_ros2` and `waterlinked_sonar_3d15` in the same workspace
- Python 3 packages: NumPy, SciPy, CVXPY, and OSQP

From the workspace root:

```bash
source /opt/ros/humble/setup.zsh
rosdep install --from-paths src --ignore-src -r -y \
  --skip-keys="python3-cvxpy python3-osqp"
python -m pip install cvxpy osqp
colcon build --symlink-install --packages-select mr_pinchy_interface
source install/setup.zsh
```

## Run

Start the hardware interfaces:

```bash
ros2 launch mr_pinchy_interface brov_bringup.launch.py
```

In another terminal, start the EKF, velocity controller, sonar, joystick
teleoperation, and RViz:

```bash
source install/setup.zsh
ros2 launch mr_pinchy_interface start_ctrl.launch.py
```

The launch file above already starts the EKF and velocity controller. To use
keyboard control, keep it running and load the helper in another terminal from
the workspace root:

```bash
source src/mr_pinchy/setup_env.sh
vel_ctrl_keyboard
```

For waypoint control, replace the keyboard command with:

```bash
ros2 run mr_pinchy_interface bluerov2_wp_ctrl
```

Remember to comment out the joystick or keyboard command in the launch file if you want to use waypoint control.

Then send `/goal_pose` from RViz. Use only one command source at a time.

## Conventions

Frame IDs do not use a leading `/`.

| Frame | Convention and use |
| --- | --- |
| `map` | Fixed world frame used by RViz goals and sonar filtering. |
| `mocap` | EKF world/odometry frame; the EKF publishes `mocap -> mr_pinchy/base_link_ekf`. |
| `mr_pinchy/base_link_ekf` | Vehicle body frame in FRD convention: x forward, y right, z down. Odometry twist and low-level control use this frame. |
| `mr_pinchy/base_link_ekf_flu` | ROS body frame in FLU convention: x forward, y left, z up. Keyboard, joystick, and waypoint velocity commands use this frame. |

The EKF publishes a static 180-degree rotation about x between the FRD and FLU
body frames. If `map` and `mocap` are distinct, another node must provide the
`map -> mocap` transform.

## Main topics

| Topic | Purpose |
| --- | --- |
| `/mr_pinchy/cmd_vel` | Stamped velocity command |
| `/mocap/mr_pinchy/odom_ekf` | Filtered odometry |
| `/mavros/manual_control/send` | ArduSub manual-control output |
| `/goal_pose` | Waypoint goal |
| `/sonar_filter/point_cloud` | Filtered sonar cloud |

The controller publishes neutral output when commands or odometry time out, or
when the estimated position leaves its configured tank bounds. Verify frames,
bounds, and gains before arming the vehicle.
