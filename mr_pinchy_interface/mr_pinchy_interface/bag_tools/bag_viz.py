#!/usr/bin/env python3
"""Make a copy of a /pinchy bag for presentation in RViz: velocity arrows and a video topic.

    ros2 run mr_pinchy_interface bag_viz <bag_dir> [--video clip.mp4] [--video-start 0.0] [--other bubble]

Writes <bag_dir>_viz with everything from the bag plus
  /viz/velocity                       MarkerArray, 10 Hz
      mr_pinchy: two arrows on the robot, the joystick command (blue) and the command
                 corrected by the safety filter (orange); 1 m of arrow = 0.2 m/s.
      other robot: no pose is recorded for it, so its input is drawn on a gauge (grey box)
                 next to the tank: a violet arrow for forward / lateral. Direction only,
                 decoded from /<other>/mavros/rc/out (see bag_report). No text labels.
  /scene_video/image_raw/compressed   the clip's frames (JPEG), first frame at bag time
                 --video-start seconds, so an external video replays in sync with the bag.

Replay:  bag_rviz <bag_dir>_viz rviz_config:=view_bag_viz.rviz   (or: ros2 launch ... view_bag.launch.py)
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import rosbag2_py
import yaml
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
from rclpy.serialization import deserialize_message, serialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import CompressedImage
from visualization_msgs.msg import Marker, MarkerArray

from mr_pinchy_interface.bag_tools.bag_report import decode_rc_out

ROBOT_FRAME = "mr_pinchy/base_link_ekf_flu"
WORLD_FRAME = "map"                    # z up; tank spans x -2.5..2.5 (width), y 0..9 (length)
ARROW_M_PER_MPS = 5.0                  # 0.2 m/s -> 1 m
GAUGE_XYZ = (3.6, 2.0, -1.2)           # beside the tank
GAUGE_M_PER_DEMAND = 4.0               # full stick at 25 % gain -> 1 m
BLUE, ORANGE, GREEN, VIOLET = (0.15, 0.49, 0.88), (0.96, 0.45, 0.19), (0.0, 0.72, 0.58), (0.42, 0.30, 0.89)
INK = (0.1, 0.1, 0.1)


def stamp(t_ns: int) -> Time:
    return Time(sec=int(t_ns // 1_000_000_000), nanosec=int(t_ns % 1_000_000_000))


def marker(kind, ns, mid, frame, t_ns, rgb, **kw) -> Marker:
    m = Marker(type=kind, action=Marker.ADD, ns=ns, id=mid)
    m.header.frame_id, m.header.stamp = frame, stamp(t_ns)
    if frame != WORLD_FRAME:                                 # robot frame: follow it with the latest transform;
        m.header.stamp, m.frame_locked = Time(), True        # a time-stamped lookup fails when TF arrives a moment later
    m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 1.0)
    m.pose.orientation.w = 1.0
    for key, value in kw.items():
        setattr(m, key, value)
    return m


def arrow(ns, mid, frame, t_ns, rgb, start, vec) -> Marker:
    m = marker(Marker.ARROW, ns, mid, frame, t_ns, rgb)
    end = [s + v for s, v in zip(start, vec)]
    m.points = [Point(x=float(start[0]), y=float(start[1]), z=float(start[2])),
                Point(x=float(end[0]), y=float(end[1]), z=float(end[2]))]
    m.scale.x, m.scale.y, m.scale.z = 0.08, 0.18, 0.22      # shaft diameter, head diameter, head length
    if np.linalg.norm(vec) < 0.02:                           # too short to draw: hide it
        m.color.a = 0.0
    return m


def text(ns, mid, frame, t_ns, xyz, string, size=0.13) -> Marker:
    m = marker(Marker.TEXT_VIEW_FACING, ns, mid, frame, t_ns, INK, text=string)
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in xyz)
    m.scale.z = size
    return m


def latest(t: np.ndarray, x: np.ndarray, t_ns: int, max_age_s: float):
    i = np.searchsorted(t, t_ns, side="right") - 1
    return x[i] if i >= 0 and (t_ns - t[i]) * 1e-9 <= max_age_s else None


def video_frames(path: str, width: int = 960, fps: float = 25.0) -> list:
    """Decode the clip into JPEG frames with ffmpeg (no OpenCV needed)."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"fps={fps},scale={width}:-2",
                          "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "6", "-"], capture_output=True, check=True).stdout
    frames, start = [], 0
    while True:
        a = raw.find(b"\xff\xd8", start)
        b = raw.find(b"\xff\xd9", a + 2)
        if a < 0 or b < 0:
            return frames
        frames.append(raw[a:b + 2])
        start = b + 2


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
    if not args:
        sys.exit(__doc__)
    bag, other = args[0].rstrip("/"), opt("--other", "bubble")
    video, video_start, fps = opt("--video", None), float(opt("--video-start", 0.0)), 25.0
    out = f"{bag}_viz"
    if os.path.isfile(f"{out}/metadata.yaml"):               # replace our own previous output
        shutil.rmtree(out)

    meta = yaml.safe_load(open(f"{bag}/metadata.yaml"))["rosbag2_bagfile_information"]
    storage = rosbag2_py.StorageOptions(uri=bag, storage_id=meta["storage_identifier"])
    reader = rosbag2_py.SequentialReader()
    reader.open(storage, rosbag2_py.ConverterOptions("cdr", "cdr"))
    topics = reader.get_all_topics_and_types()
    types = {t.name: t.type for t in topics}
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=out, storage_id=meta["storage_identifier"]),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    for topic in topics:
        writer.create_topic(topic)
    writer.create_topic(rosbag2_py.TopicMetadata(name="/viz/velocity", type="visualization_msgs/msg/MarkerArray",
                                                 serialization_format="cdr"))

    # ---- copy the bag, collecting the signals the markers need ----
    names = {"ref": "/pinchy/cmd_vel_ref", "cmd": "/pinchy/cmd_vel", "odom": "/pinchy/odometry/filtered",
             "rc": f"/{other}/mavros/rc/out"}
    sig = {k: ([], []) for k in names}
    t_first = t_last = None
    while reader.has_next():
        topic, data, t = reader.read_next()
        writer.write(topic, data, t)
        if topic != "/tf_static":
            t_first, t_last = (t if t_first is None else t_first), t
        for key, name in names.items():
            if topic != name:
                continue
            m = deserialize_message(data, get_message(types[topic]))
            if key in ("ref", "cmd"):
                value = (m.twist.linear.x, m.twist.linear.y)
            elif key == "odom":                              # FRD -> FLU
                value = (m.twist.twist.linear.x, -m.twist.twist.linear.y)
            elif len(m.channels) >= 4:
                value = tuple(decode_rc_out(np.array([m.channels[:8]], dtype=float))[0])   # yaw, forward, lateral
            else:
                continue
            sig[key][0].append(t)
            sig[key][1].append(value)
    sig = {k: (np.array(t), np.array(x)) for k, (t, x) in sig.items()}

    # ---- velocity markers at 10 Hz ----
    gx, gy, gz = GAUGE_XYZ
    n_markers = 0
    for t in range(t_first, t_last, 100_000_000):
        ref = latest(*sig["ref"], t, 0.3)
        ref = np.zeros(2) if ref is None else ref           # the filter treats an old reference as zero
        cmd, rc = latest(*sig["cmd"], t, 0.3), latest(*sig["rc"], t, 1.5)
        ms = []
        for mid, (label, rgb, v, z) in enumerate([("reference", BLUE, ref, 0.45), ("filtered", ORANGE, cmd, 0.30)]):
            v = np.zeros(2) if v is None else v
            ms.append(arrow("pinchy_" + label, mid, ROBOT_FRAME, t, rgb, (0.0, 0.0, z),
                            (ARROW_M_PER_MPS * v[0], ARROW_M_PER_MPS * v[1], 0.0)))
        # other robot: gauge beside the tank; gauge "forward" is drawn along -y (towards the x = 0 end)
        body = marker(Marker.CUBE, "other_body", 20, WORLD_FRAME, t, (0.75, 0.75, 0.75))
        body.pose.position.x, body.pose.position.y, body.pose.position.z = gx, gy, gz
        body.scale.x, body.scale.y, body.scale.z = 0.35, 0.45, 0.25
        ms.append(body)
        yaw, fwd, lat = (0.0, 0.0, 0.0) if rc is None else rc
        ms.append(arrow("other_input", 21, WORLD_FRAME, t, VIOLET, (gx, gy, gz + 0.2),
                        (-GAUGE_M_PER_DEMAND * lat, -GAUGE_M_PER_DEMAND * fwd, 0.0)))
        writer.write("/viz/velocity", serialize_message(MarkerArray(markers=ms)), t)
        n_markers += 1

    # ---- video frames ----
    n_frames = 0
    if video:
        writer.create_topic(rosbag2_py.TopicMetadata(name="/scene_video/image_raw/compressed",
                                                     type="sensor_msgs/msg/CompressedImage", serialization_format="cdr"))
        for k, jpeg in enumerate(video_frames(video, fps=fps)):
            t = t_first + int((video_start + k / fps) * 1e9)
            if t > t_last:
                break
            img = CompressedImage(format="jpeg", data=jpeg)
            img.header.stamp, img.header.frame_id = stamp(t), "scene_camera"
            writer.write("/scene_video/image_raw/compressed", serialize_message(img), t)
            n_frames += 1
    del writer
    print(f"{out}: {n_markers} marker messages, {n_frames} video frames, {(t_last - t_first) * 1e-9:.1f} s")


if __name__ == "__main__":
    main()
