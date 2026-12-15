#!/usr/bin/env python3
"""Cut a time window out of a bag into a new bag.

    ros2 run mr_pinchy_interface bag_cut <bag_dir> <start> [end] [--video-time]

start / end are seconds or m:ss from the start of the bag (end defaults to the end of the
bag). With --video-time they count from the first scene-camera frame instead, i.e. the
time shown by the player for the bag_video .mp4.

All /tf_static messages are kept whatever their time (they are latched; without them the
cut has no static frames) and are written at the start of the cut.
Output: <bag_dir>_cut_<start>_<end>, same storage format.
"""
import sys

import rosbag2_py
import yaml

CAMERA_TOPIC = "/qualisys/camera_6/image_raw/compressed"


def seconds(text: str) -> float:
    parts = [float(p) for p in text.split(":")]
    return parts[0] if len(parts) == 1 else 60.0 * parts[0] + parts[1]


def open_reader(bag: str, storage: str) -> rosbag2_py.SequentialReader:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage), rosbag2_py.ConverterOptions("cdr", "cdr"))
    return reader


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        sys.exit(__doc__)
    bag = args[0].rstrip("/")
    info = yaml.safe_load(open(f"{bag}/metadata.yaml"))["rosbag2_bagfile_information"]
    storage = info["storage_identifier"]
    bag_start = info["starting_time"]["nanoseconds_since_epoch"]
    bag_end = bag_start + info["duration"]["nanoseconds"]

    origin = bag_start
    if "--video-time" in sys.argv:
        reader = open_reader(bag, storage)
        reader.set_filter(rosbag2_py.StorageFilter(topics=[CAMERA_TOPIC]))
        if not reader.has_next():
            sys.exit(f"--video-time: no {CAMERA_TOPIC} in the bag")
        origin = reader.read_next()[2]
    t_start = origin + int(seconds(args[1]) * 1e9)
    t_end = origin + int(seconds(args[2]) * 1e9) if len(args) > 2 else bag_end
    label = lambda t: f"{int((t - origin) * 1e-9)}s"
    out = f"{bag}_cut_{label(t_start)}_{label(t_end)}"

    reader = open_reader(bag, storage)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=out, storage_id=storage), rosbag2_py.ConverterOptions("cdr", "cdr"))
    for topic in reader.get_all_topics_and_types():
        writer.create_topic(topic)

    kept = 0
    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic == "/tf_static" and t <= t_end:
            writer.write(topic, data, max(t, t_start))
        elif t_start <= t <= t_end:
            writer.write(topic, data, t)
        else:
            continue
        kept += 1
    del writer
    print(f"{out}: {kept} messages, {(t_end - t_start) * 1e-9:.1f} s "
          f"(bag time {(t_start - bag_start) * 1e-9:.1f} s to {(t_end - bag_start) * 1e-9:.1f} s)")


if __name__ == "__main__":
    main()
