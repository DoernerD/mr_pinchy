# mr_pinchy_slam

Global localization and mapping for mr_pinchy from the Water Linked 3D-15 sonar,
the Nucleus DVL/IMU/AHRS and its pressure depth. Two layers, both off-the-shelf:

| Layer | Node | In | Out |
|---|---|---|---|
| Odometry | `robot_localization` ekf_node | DVL velocity, gyro, AHRS roll/pitch, depth | `odom -> mr_pinchy/base_link_ekf`, `/odometry/filtered` |
| SLAM | `rtabmap_slam` rtabmap | sonar cloud + odom TF | `map -> odom`, `/rtabmap/cloud_map`, database on disk |

The odometry layer is shared with `mr_pinchy_interface`: its `dvl_ahrs_bridge` repacks the
Nucleus AHRS packet into a `sensor_msgs/Imu` (orientation) and a depth pose, and its
`config/ekf_dvl.yaml` configures the EKF (the same estimator as `teleop_dvl.launch.py`).
Here the odom frame is named `odom` and the heading is the absolute AHRS heading.

## Frames

`map -> odom -> mr_pinchy/base_link_ekf -> {base_link_ekf_flu, sonar_link_ekf, dvl_link}`

`map` and `odom` are NED (x north, y east, z down), like the mocap frame; the body
frame is FRD. That is what the AHRS quaternion, the DVL velocity and the depth are
natively in, so nothing is converted. `map -> map_enu` and `odom -> odom_enu` are
z-up copies for RViz, published as children so they cannot clash with the lab's
permanent `mocap -> map` static transform (which simply becomes `map`'s parent).

## Install

```bash
sudo apt install ros-humble-rtabmap-slam ros-humble-rtabmap-viz   # viz optional
cd ~/workspace/underwater_ws
source venv/bin/activate && source /opt/ros/humble/setup.zsh
venv/bin/python -m colcon build --base-paths src --packages-select mr_pinchy_slam --symlink-install
source install/setup.zsh
```

## Run

```bash
ros2 launch mr_pinchy_interface bringup.launch.py   # sensors, as usual
ros2 launch mr_pinchy_slam slam.launch.py                # mapping, new database
```

Useful arguments:

| Argument | Default | Meaning |
|---|---|---|
| `delete_db_on_start` | `true` | `false` keeps extending `database_path` |
| `localization` | `false` | `true`: localize in the saved map, do not add to it |
| `database_path` | `~/.ros/mr_pinchy_sonar.db` | RTAB-Map memory of the environment |
| `cloud_topic` | `/sonar_filter/point_cloud` | denoised sonar cloud fed to RTAB-Map |
| `start_sonar_filter` | `true` | set `false` if teleop_dvl_safety already runs sonar_filter |
| `sonar_max_range` | `4.0` | range cut of the denoiser (m) |
| `legacy_sonar_frame` | `false` | also publish `mr_pinchy/sonar_link` (clouds in old bags use it) |
| `rviz` | `true` | |

Odometry alone (no RTAB-Map needed): `ros2 launch mr_pinchy_slam odom.launch.py rviz:=true`
(RViz fixed frame `odom_enu`, the z-up copy of `odom`; raw sonar cloud shown if the sonar is running).

Do not run the mocap-based `brov_odom_ekf` or `teleop_dvl.launch.py` at the same time:
they also publish a parent of `mr_pinchy/base_link_ekf`.

## Check the odometry against mocap

Any bag with `/nucleus_node/ahrs_packets`, `/dvl/velocity`, `/dvl/imu` and
`/mocap/mr_pinchy/pose`:

```bash
src/mr_pinchy/mr_pinchy_slam/scripts/replay_eval.sh data_rosbag/diver_3
```

It replays on ROS domain 77, records `/odometry/filtered`, then aligns it to mocap
and prints position / yaw drift.

## Validation so far (diver_3 bag, 400 s, ~20 m path in the tank, mocap as truth)

Position error after aligning the first 30 s (so it shows drift), yaw error likewise:

| Variant | Loop closures | pos rmse | pos final | yaw rmse |
|---|---|---|---|---|
| EKF, gyro-only yaw | - | 0.23 m | 0.48 m | 31 deg (drifts) |
| EKF + AHRS heading (default) | - | 0.24 m | 0.38 m | 13 deg (bounded) |
| RTAB-Map, ICP ratio 0.1 / dist 0.3 | 34 | 0.56 m | 0.22 m | 19 deg |
| RTAB-Map, ratio 0.2 / dist 0.2 (default) | 13 | 0.16 m | 0.14 m | 17 deg |

Loose ICP acceptance makes it worse than dead reckoning: the sonar's 90x40 deg
view of flat tank walls gives ICP little to lock on to. The default is the strict
setting; if the map still gets corrupted in a new environment, set
`RGBD/ProximityBySpace: "false"` and you keep the odometry plus the map memory,
with no corrections. Offline tuning on a saved database is fast:

```bash
rtabmap-reprocess --uwarn --Icp/CorrespondenceRatio 0.2 in.db out.db
rtabmap-export --poses --poses_format 10 --output out out.db
ros2 run mr_pinchy_slam eval_odom_vs_mocap <bag_with_mocap> --odom-tum out_poses.txt
```

## Tuning knobs

- `mr_pinchy_interface/config/ekf_dvl.yaml`: `imu1_config` 6th entry fuses the AHRS magnetic heading.
  On the diver_3 bag it keeps yaw within about 10 deg of mocap over 400 s, while
  gyro-only yaw drifted to 57 deg, so it is on. Turn it off if heading is unusable
  (steel nearby). `twist0_rejection_threshold` gates DVL outliers.
- `config/rtabmap.yaml`: `Icp/CorrespondenceRatio` and `Icp/MaxCorrespondenceDistance`
  decide which loop closures are accepted (larger ratio / smaller distance = stricter).
  `RGBD/ProximityPathMaxNeighbors` is how many past scans are merged before ICP.
  `RGBD/NeighborLinkRefining` would let ICP also correct consecutive poses (off: trust the DVL).
