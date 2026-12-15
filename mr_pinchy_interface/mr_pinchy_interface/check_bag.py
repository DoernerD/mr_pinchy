#!/usr/bin/env python3
"""Check a recorded bag for lost messages.

    ros2 run mr_pinchy_interface check_bag <bag_dir> [namespace]

namespace defaults to /pinchy (start_ctrl_dvl.launch.py); pass "" for bags recorded
before the namespace existed (topics like /dvl/velocity, /mr_pinchy/cmd_vel).

Two checks:
1. Recorder losses (proof): sonar_filter and the DSP map copy the raw cloud's header
   stamp. A downstream cloud whose upstream stamp is not in the bag proves the recorder
   lost the upstream message (the node did receive it). Downstream clouds stamped before
   the first recorded upstream cloud are skipped: the recorder subscribes to the topics
   one after another at start-up.
2. Gaps: per topic, intervals longer than 0.5 s (or 2.5x the topic's own period, for
   slow topics such as the 1 Hz mavros state). These matter for control whether the
   sender or the recorder caused them. Short gaps are not counted: 100 Hz sensors
   arrive with jitter and some topics publish several messages per cycle. The joystick
   reference only publishes while the deadman is held, so its gaps are not counted.
   /tf_static is latched (one message per publisher) and is skipped.
"""
import sys

import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

SKIP_TOPICS = {"/tf_static"}
GAP_LIMIT = 0.5  # s


def topic_names(ns: str) -> dict:
    """Topic names of the mocap-free stack in namespace ns ("" = pre-namespace bags)."""
    cmd = f"{ns}/" if ns else "/mr_pinchy/"
    return {
        "cmd_vel_ref": f"{cmd}cmd_vel_ref",
        "sonar_chain": [f"{ns}/sonar_node/point_cloud", f"{ns}/sonar_filter/point_cloud",
                        f"{ns}/dsp/particle_pc_resampled"],
        "expected": [  # topics the test needs, with their nominal rate (Hz)
            (f"{ns}/odometry/filtered", 50), (f"{ns}/dvl/velocity", 6), (f"{ns}/dvl/imu", 100),
            (f"{ns}/nucleus_node/ahrs_packets", 100), (f"{ns}/sonar_node/point_cloud", 6),
            (f"{ns}/sonar_filter/point_cloud", 6), (f"{ns}/dsp/particle_pc_resampled", 6),
            (f"{cmd}cmd_vel", 50), (f"{ns}/mavros/manual_control/send", 20), ("/tf", 50),
        ],
    }


def read_bag(uri: str, chain: list):
    meta = yaml.safe_load(open(f"{uri}/metadata.yaml"))["rosbag2_bagfile_information"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id=meta["storage_identifier"]),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    recv, stamps = {t: [] for t in types}, {t: [] for t in chain}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        recv[topic].append(t_ns * 1e-9)
        if topic in stamps:
            h = deserialize_message(data, get_message(types[topic])).header.stamp
            stamps[topic].append(h.sec * 1_000_000_000 + h.nanosec)
    return recv, stamps


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    ns = (sys.argv[2] if len(sys.argv) == 3 else "/pinchy").rstrip("/")
    names = topic_names(ns)
    recv, stamps = read_bag(sys.argv[1].rstrip("/"), names["sonar_chain"])
    lost_total, long_gaps = 0, 0

    print(f"{'topic':40s} {'n':>6s} {'Hz':>6s} {'max gap':>8s} {'long gaps':>10s}")
    for topic in sorted(set(recv) - SKIP_TOPICS):
        t = np.array(recv[topic])
        if len(t) < 3:
            print(f"{topic:40s} {len(t):6d}   (too few messages)")
            continue
        dt = np.diff(t)
        n_gaps = int(np.sum(dt > max(GAP_LIMIT, 2.5 * np.median(dt))))
        # event topics: joystick reference (deadman), QP timing (only when the filter solves a QP)
        burst = topic == names["cmd_vel_ref"] or topic.endswith("/safety_filter/qp_ms")
        long_gaps += 0 if burst else n_gaps
        print(f"{topic:40s} {len(t):6d} {1 / np.median(dt):6.1f} {dt.max():7.2f}s {n_gaps:10d}"
              + ("  (event topic, gaps expected)" if burst else ""))

    print("\nSonar chain (downstream stamp with no upstream stamp = recorder lost the upstream message):")
    chain = names["sonar_chain"]
    for up, down in zip(chain, chain[1:]):
        if stamps[up] and stamps[down]:
            first_up = min(stamps[up])
            lost = len({t for t in stamps[down] if t >= first_up} - set(stamps[up]))
            lost_total += lost
            print(f"  {up} lost: {lost} (of {len(stamps[down])} {down})")

    print("\nExpected topics:")
    for topic, hz in names["expected"]:
        n = len(recv.get(topic, []))
        print(f"  {'OK     ' if n else 'MISSING'} {topic} ({n} msgs, nominal {hz} Hz)")
    if not recv.get(names["cmd_vel_ref"]):
        print(f"  WARNING {names['cmd_vel_ref']} has no messages (deadman never held, or not recorded)")

    # Other robots in the bag (e.g. /bubble): what their mavros reported and what commanded them.
    others = sorted({t.split("/")[1] for t in recv if "/mavros/" in t} - {ns.strip("/")})
    for robot in others:
        count = lambda suffix: len(recv.get(f"/{robot}/mavros/{suffix}", []))
        print(f"\nOther robot /{robot}: state {count('state')}, thruster PWM rc/out {count('rc/out')}, "
              f"imu {count('imu/data')} msgs")
        cmds = {c: count(c) for c in ("rc/override", "manual_control/send")}
        print("  commands through ROS: " + ", ".join(f"{c} {n}" for c, n in cmds.items())
              + ("" if any(cmds.values()) else "  -> NONE recorded (not driven through ROS, or its controller was off)"))
    if not others:
        print("\nNo other robot's mavros topics in this bag.")

    print(f"\nRecorder losses (sonar chain): {lost_total}   long gaps: {long_gaps}"
          + ("  -> bag looks complete" if lost_total == 0 and long_gaps == 0 else ""))


if __name__ == "__main__":
    main()
