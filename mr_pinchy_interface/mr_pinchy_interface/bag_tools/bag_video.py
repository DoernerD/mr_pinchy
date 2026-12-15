#!/usr/bin/env python3
"""Turn a bag's compressed camera topic into an .mp4 next to the bag, and play it.

    ros2 run mr_pinchy_interface bag_video <bag_dir> [topic] [--no-play]

Default topic: /qualisys/camera_6/image_raw/compressed (the scene camera, JPEG frames).
The frames go straight into ffmpeg; the video runs at the bag's average frame rate.
"""
import subprocess
import sys

import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage

DEFAULT_TOPIC = "/qualisys/camera_6/image_raw/compressed"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    bag = args[0].rstrip("/")
    topic = args[1] if len(args) > 1 else DEFAULT_TOPIC
    out = f"{bag}_{topic.strip('/').split('/')[1]}.mp4"

    meta = yaml.safe_load(open(f"{bag}/metadata.yaml"))["rosbag2_bagfile_information"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=meta["storage_identifier"]),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    frames, stamps = [], []
    while reader.has_next():
        _, data, t_ns = reader.read_next()
        frames.append(bytes(deserialize_message(data, CompressedImage).data))
        stamps.append(t_ns * 1e-9)
    if len(frames) < 2:
        sys.exit(f"No frames on {topic} in {bag}")
    fps = (len(frames) - 1) / (stamps[-1] - stamps[0])
    print(f"{len(frames)} frames over {stamps[-1] - stamps[0]:.1f} s ({fps:.1f} fps) -> {out}")

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", f"{fps:.3f}", "-c:v", "mjpeg",
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
         "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", out],
        stdin=subprocess.PIPE)
    for frame in frames:
        ffmpeg.stdin.write(frame)
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        sys.exit("ffmpeg failed")
    if "--no-play" not in sys.argv:
        subprocess.Popen(["xdg-open", out], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)


if __name__ == "__main__":
    main()
