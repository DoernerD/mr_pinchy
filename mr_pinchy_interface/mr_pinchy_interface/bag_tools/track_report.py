#!/usr/bin/env python3
"""Tracking report of a /pinchy bag recorded with track_dvl.launch.py.

    ros2 run mr_pinchy_interface track_report <bag_dir> [--mocap]

A run is one stretch of /pinchy/trajectory_tracker/reference (LB press to LB press). For
each run it prints a summary and writes <bag>_track_<n>.png:

  position error   reference minus odometry; along the path (positive: robot behind the
                   reference) and across it, where the reference moves
  velocity         cmd_vel against the odometry twist (body frame), and how far the
                   measured velocity is behind the command
  heading          reference against odometry, in degrees from the start heading
  sticks           what low_level_twist_controller sent; saturated = x or y at full stick

The odometry is the DVL EKF (/pinchy/odometry/filtered), so its own drift is not part of these
numbers. --mocap: the run was tracked on /pinchy/odometry/mocap (track_dvl.launch.py mocap:=true);
the errors are then against the mocap + DVL + gyro estimate, in the tank frame.
"""
import math
import sys

import matplotlib.pyplot as plt
import numpy as np

from mr_pinchy_interface.bag_tools.bag_report import BLUE, INK, INK2, ORANGE, VIOLET, read, style

DVL_ODOM, MOCAP_ODOM = "/pinchy/odometry/filtered", "/pinchy/odometry/mocap"
REF = "/pinchy/trajectory_tracker/reference"
CMD, STICK = "/pinchy/cmd_vel", "/pinchy/mavros/manual_control/send"
RATE = 50.0        # Hz, common time base
MOVING = 0.02      # m/s, reference speed above which along/across errors are defined


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def resample(t: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Columns 1.. of samples (column 0 = time), linearly interpolated at t."""
    return np.column_stack([np.interp(t, samples[:, 0], samples[:, k]) for k in range(1, samples.shape[1])])


def delay(command: np.ndarray, measured: np.ndarray, max_delay: float = 1.5) -> float:
    """Shift of `measured` behind `command` (s) with the smallest mean square difference."""
    shifts = range(min(int(max_delay * RATE), len(command) // 2))
    if np.std(command) < 1e-3 or not shifts:
        return float("nan")
    costs = [np.mean((command[:len(command) - k] - measured[k:]) ** 2) for k in shifts]
    best = int(np.argmin(costs))
    return best / RATE if best < len(costs) - 1 else float("nan")  # no minimum inside the search range


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(np.square(x)))) if np.isfinite(x).any() else float("nan")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bag = sys.argv[1].rstrip("/")
    ODOM = MOCAP_ODOM if "--mocap" in sys.argv[2:] else DVL_ODOM
    data = read(bag, [ODOM, REF, CMD, STICK])
    if not data[REF]:
        sys.exit(f"no {REF} in {bag}: was the tracker running and started with LB?")

    odom = np.array([(t, m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z,
                      yaw_of(m.pose.pose.orientation), m.twist.twist.linear.x, m.twist.twist.linear.y,
                      m.twist.twist.angular.z) for t, m in data[ODOM]])
    ref = np.array([(t, m.pose.position.x, m.pose.position.y, m.pose.position.z, yaw_of(m.pose.orientation))
                    for t, m in data[REF]])
    cmd = np.array([(t, m.twist.linear.x, m.twist.linear.y, m.twist.angular.z) for t, m in data[CMD]])
    stick = np.array([(t, m.x, m.y, m.r) for t, m in data[STICK]])
    odom[:, 4], ref[:, 4] = np.unwrap(odom[:, 4]), np.unwrap(ref[:, 4])

    runs = np.split(ref, np.where(np.diff(ref[:, 0]) > 1.0)[0] + 1)
    print(f"{bag.split('/')[-1]}: {len(runs)} run(s)")
    for n, run in enumerate(runs, start=1):
        t = np.arange(run[0, 0], run[-1, 0], 1.0 / RATE)
        if len(t) < RATE:
            continue
        p_ref, p = resample(t, run[:, :4]), resample(t, odom[:, :4])
        yaw_ref, yaw = resample(t, run[:, [0, 4]])[:, 0], resample(t, odom[:, [0, 4]])[:, 0]
        nu, nu_cmd, sticks = resample(t, odom[:, [0, 5, 6, 7]]), resample(t, cmd), resample(t, stick)

        error = p_ref - p
        distance = np.linalg.norm(error[:, :2], axis=1)
        v_ref = np.gradient(p_ref[:, :2], t, axis=0)
        speed = np.linalg.norm(v_ref, axis=1)
        tangent = v_ref / np.maximum(speed, 1e-9)[:, None]
        along = np.where(speed > MOVING, np.sum(error[:, :2] * tangent, axis=1), np.nan)
        across = np.where(speed > MOVING, error[:, 0] * tangent[:, 1] - error[:, 1] * tangent[:, 0], np.nan)
        heading = np.degrees([math.remainder(a - b, math.tau) for a, b in zip(yaw_ref, yaw)])  # reference - odometry
        saturated = np.mean(np.abs(sticks[:, :2]).max(axis=1) >= 990.0)

        print(f"  run {n}: {t[0]:.1f}-{t[-1]:.1f} s of the bag ({t[-1] - t[0]:.0f} s)")
        print(f"    position error  mean {100 * distance.mean():.1f} cm, max {100 * distance.max():.1f} cm; "
              f"along the path rms {100 * rms(along):.1f} cm (mean {100 * np.nanmean(along):+.1f}), "
              f"across rms {100 * rms(across):.1f} cm; depth max {100 * np.abs(error[:, 2]).max():.1f} cm")
        print(f"    heading error   rms {rms(heading):.1f} deg, max {np.abs(heading).max():.1f} deg")
        for k, (axis, unit) in enumerate((("surge", "m/s"), ("sway", "m/s"), ("yaw rate", "rad/s"))):
            print(f"    {axis:8s}        error rms {rms(nu_cmd[:, k] - nu[:, k]):.3f} {unit}; "
                  f"measured {delay(nu_cmd[:, k], nu[:, k]):.2f} s behind the command")
        print(f"    sticks          rms x {rms(sticks[:, 0]):.0f}, y {rms(sticks[:, 1]):.0f}, r {rms(sticks[:, 2]):.0f} "
              f"of 1000; saturated {100 * saturated:.1f} % of the time; "
              f"change per second rms x {rms(np.gradient(sticks[:, 0], t)):.0f}, y {rms(np.gradient(sticks[:, 1], t)):.0f}")

        fig = plt.figure(figsize=(13, 9.5))
        grid = fig.add_gridspec(5, 2, width_ratios=(1.0, 1.3))
        top = fig.add_subplot(grid[:, 0])  # top view: start heading up, right is right (z is down)
        top.plot(p_ref[:, 1], p_ref[:, 0], color=ORANGE, linewidth=2.0, label="reference")
        top.plot(p[:, 1], p[:, 0], color=BLUE, linewidth=2.0, label="odometry")
        top.plot(p[0, 1], p[0, 0], "o", color=INK, markersize=6, label="start")
        top.set_aspect("equal", adjustable="datalim")
        top.set_xlabel("y, odometry frame [m]", color=INK2, fontsize=9)
        style(top, "x, odometry frame [m]")
        top.legend(frameon=False, fontsize=9)

        rows = [fig.add_subplot(grid[k, 1]) for k in range(5)]
        tt = t - t[0]
        rows[0].plot(tt, 100 * distance, color=INK, linewidth=1.5, label="distance")
        rows[0].plot(tt, 100 * along, color=ORANGE, linewidth=1.5, label="along the path")
        rows[0].plot(tt, 100 * across, color=VIOLET, linewidth=1.5, label="across")
        style(rows[0], "position error [cm]")
        for k, axis in enumerate(("surge", "sway")):
            rows[1 + k].plot(tt, nu_cmd[:, k], color=ORANGE, linewidth=1.5, label="command")
            rows[1 + k].plot(tt, nu[:, k], color=BLUE, linewidth=1.5, label="measured")
            style(rows[1 + k], f"{axis} [m/s]")
        turned = np.degrees(yaw_ref - yaw_ref[0])
        rows[3].plot(tt, turned, color=ORANGE, linewidth=1.5, label="reference")
        rows[3].plot(tt, turned - heading, color=BLUE, linewidth=1.5, label="measured")
        style(rows[3], "heading [deg]")
        rows[4].plot(tt, sticks[:, 0], color=BLUE, linewidth=1.2, label="x (surge)")
        rows[4].plot(tt, sticks[:, 1], color=ORANGE, linewidth=1.2, label="y (sway)")
        rows[4].plot(tt, sticks[:, 2], color=VIOLET, linewidth=1.2, label="r (yaw)")
        rows[4].set_ylim(-1050, 1050)
        style(rows[4], "stick")
        rows[4].set_xlabel("time since the start of the run [s]", color=INK2, fontsize=9)
        for ax in rows:
            ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 0.98))  # above the panel
        fig.suptitle(f"{bag.split('/')[-1]}, run {n}: mean error {100 * distance.mean():.1f} cm, "
                     f"max {100 * distance.max():.1f} cm", x=0.01, ha="left", fontsize=10.5, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(f"{bag}_track_{n}.png", dpi=140)
        plt.close(fig)
        print(f"    wrote {bag}_track_{n}.png")


if __name__ == "__main__":
    main()
