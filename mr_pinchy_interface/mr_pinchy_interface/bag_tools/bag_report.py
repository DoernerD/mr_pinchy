#!/usr/bin/env python3
"""Velocity report of a /pinchy bag: reference vs filtered command, and the other robot's input.

    ros2 run mr_pinchy_interface bag_report <bag_dir> [--other bubble] [--gain 0.25]

Writes next to the bag:
  <bag>_report.png   one panel per quantity over bag time
  <bag>_report.csv   the same numbers on the cmd_vel time base (50 Hz)

mr_pinchy (body frame, x forward, y left):
  reference  /pinchy/cmd_vel_ref        joystick
  filtered   /pinchy/cmd_vel            safety filter output
  measured   /pinchy/odometry/filtered  DVL EKF (converted from FRD to FLU)
  barrier    /pinchy/safety_filter/h_b  the filter's barrier value; negative = inside the safety margin
  clearance  horizontal distance from the robot centre to the nearest obstacle point, minus the
             robot radius (--radius, default 0.5 m as in the filter), from two sources:
             the filtered sonar scan (only what is in the sonar's view at that instant) and the
             DSP particle map (what the filter uses; it remembers obstacles that left the view)

Other robot: its thruster PWM (/<other>/mavros/rc/out) is turned back into ArduSub's
forward / lateral / yaw demands by inverting the BlueROV2 Heavy mixer (VECTORED_6DOF,
default motor directions). A demand is the fraction of full thrust, in [-1, 1]; with a
pilot gain g (BlueOS/Cockpit, e.g. 25%), full stick gives a demand of g, so
stick = demand / g. Forward and lateral are the pilot's input; yaw also contains the
autopilot's heading hold.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

# ArduSub VECTORED_6DOF mixer, motors 1..4 (horizontal): columns [yaw, forward, lateral].
HEAVY_HORIZONTAL = np.array([[1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]])
HEAVY_DIRECTIONS = np.array([-1, -1, 1, 1, -1, 1, 1, -1], dtype=float)  # MOT_n_DIRECTION defaults

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CRITICAL = "#dc3c3d"   # status colour, only for the h_b < 0 region
GREEN, MAGENTA = "#008a17", "#ee7fac"
SONAR_T, PARTICLE_T = "/pinchy/sonar_filter/point_cloud", "/pinchy/dsp/particle_pc_resampled"


def decode_rc_out(pwm: np.ndarray, directions=HEAVY_DIRECTIONS) -> np.ndarray:
    """Thruster PWM (N, >=4) -> ArduSub demands (N, 3) = [yaw, forward, lateral] in [-1, 1]."""
    thrust = (pwm[:, :4] - 1500.0) / 400.0 * directions[:4]
    return thrust @ np.linalg.pinv(HEAVY_HORIZONTAL).T


def read(bag: str, topics: list) -> dict:
    meta = yaml.safe_load(open(f"{bag}/metadata.yaml"))["rosbag2_bagfile_information"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=meta["storage_identifier"]),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    t0 = meta["starting_time"]["nanoseconds_since_epoch"]
    out = {t: [] for t in topics}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic in out:  # with none of the topics in the bag the filter is empty and everything is read
            out[topic].append(((t_ns - t0) * 1e-9, deserialize_message(data, get_message(types[topic]))))
    return out


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def cloud_xyz(msg) -> np.ndarray:
    """x, y, z of a PointCloud2 whose first three fields are float32 x, y, z."""
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)
    return raw[:, :12].copy().view(np.float32).reshape(-1, 3).astype(float)


def clearances(data: dict, odom_t: str, radius: float):
    """(t, clearance) from the sonar scan and from the particle map; empty arrays when not available."""
    static = {tr.child_frame_id: tr for _, m in data["/tf_static"] for tr in m.transforms}
    tf = lambda tr: (quat_matrix(tr.transform.rotation),
                     np.array([tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z]))
    t_od = np.array([s for s, _ in data[odom_t]])
    pose = [(quat_matrix(m.pose.pose.orientation),
             np.array([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z])) for _, m in data[odom_t]]
    at = lambda s: pose[min(np.searchsorted(t_od, s), len(pose) - 1)]
    sonar, particles = [], []
    if len(pose) and "mr_pinchy/sonar_link_ekf" in static:
        R_bs, t_bs = tf(static["mr_pinchy/sonar_link_ekf"])
        for s, m in data[SONAR_T]:
            pts = cloud_xyz(m)
            if len(pts):                                     # sonar -> body -> odom axes; horizontal = odom x, y
                level = (pts @ R_bs.T + t_bs) @ at(s)[0].T
                sonar.append((s, np.linalg.norm(level[:, :2], axis=1).min() - radius))
    if len(pose) and "map" in static and "mr_pinchy/odom" in static:
        (R_mm, t_mm), (R_mo, t_mo) = tf(static["map"]), tf(static["mr_pinchy/odom"])    # both children of mocap
        for s, m in data[PARTICLE_T]:
            pts = cloud_xyz(m)
            if len(pts):
                robot_map = R_mm.T @ (R_mo @ at(s)[1] + t_mo - t_mm)
                particles.append((s, np.linalg.norm(pts[:, :2] - robot_map[:2], axis=1).min() - radius))
    split = lambda rows: (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))
    return split(sonar), split(particles)


def hold(t_new: np.ndarray, t: np.ndarray, x: np.ndarray, max_age: float) -> np.ndarray:
    """Latest sample of x at each t_new (NaN when older than max_age)."""
    if len(t) == 0:
        return np.full((len(t_new), x.shape[1] if x.ndim > 1 else 1), np.nan)
    i = np.searchsorted(t, t_new, side="right") - 1
    y = x[np.clip(i, 0, None)].astype(float)
    y[(i < 0) | (t_new - t[np.clip(i, 0, None)] > max_age)] = np.nan
    return y


def style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=1.0)
    ax.axhline(0.0, color="#b0b0b0", linewidth=1.0)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    opt = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
    bag, other, gain = args[0].rstrip("/"), opt("--other", "bubble"), float(opt("--gain", 0.25))
    radius = float(opt("--radius", 0.5))
    ref_t, cmd_t, odom_t, rc_t = "/pinchy/cmd_vel_ref", "/pinchy/cmd_vel", "/pinchy/odometry/filtered", f"/{other}/mavros/rc/out"
    hb_t = "/pinchy/safety_filter/h_b"
    data = read(bag, [ref_t, cmd_t, odom_t, rc_t, hb_t, SONAR_T, PARTICLE_T, "/tf_static"])

    twist = lambda m: (m.twist.linear.x, m.twist.linear.y, m.twist.linear.z, m.twist.angular.z)
    series = lambda topic, f: (np.array([s for s, _ in data[topic]]), np.array([f(m) for _, m in data[topic]], dtype=float))
    t, cmd = series(cmd_t, twist)
    if len(t) == 0:
        sys.exit(f"No {cmd_t} in {bag}")
    t_ref, ref = series(ref_t, twist)
    # odometry twist is in the FRD body frame: FLU = (x, -y, -z), yaw rate sign flips too
    t_od, od = series(odom_t, lambda m: (m.twist.twist.linear.x, -m.twist.twist.linear.y,
                                         -m.twist.twist.linear.z, -m.twist.twist.angular.z))
    ref_h = hold(t, t_ref, ref.reshape(-1, 4), 0.3)       # the filter treats an older reference as zero
    ref_h[np.isnan(ref_h)] = 0.0
    od_h = hold(t, t_od, od.reshape(-1, 4), 0.2)

    t_hb = np.array([s for s, _ in data[hb_t]])
    hb = np.array([m.data for _, m in data[hb_t]], dtype=float)
    hb_h = hold(t, t_hb, hb.reshape(-1, 1), 0.2)

    (t_cs, c_sonar), (t_cp, c_part) = clearances(data, odom_t, radius)
    cs_h, cp_h = hold(t, t_cs, c_sonar.reshape(-1, 1), 0.5), hold(t, t_cp, c_part.reshape(-1, 1), 0.5)

    rc = [(s, m.channels) for s, m in data[rc_t] if len(m.channels) >= 4]
    t_rc = np.array([s for s, _ in rc])
    demand = decode_rc_out(np.array([c[:8] for _, c in rc], dtype=float)) if rc else np.zeros((0, 3))
    dem_h = hold(t, t_rc, demand, 1.5)

    # ---- numbers ----
    active = np.linalg.norm(ref_h[:, :2], axis=1) > 0.02
    sp_ref, sp_cmd = np.linalg.norm(ref_h[:, :2], axis=1), np.linalg.norm(cmd[:, :2], axis=1)
    print(f"{bag}: {t[-1] - t[0]:.1f} s of commands")
    print(f"  joystick active {100 * active.mean():.0f}% of the time; reference speed max {sp_ref.max():.2f} m/s")
    if active.any():
        print(f"  filter reduced the speed {100 * np.mean(sp_cmd[active] < sp_ref[active] - 0.01):.0f}% of the active time, "
              f"mean reduction {np.mean(np.clip(sp_ref[active] - sp_cmd[active], 0, None)):.3f} m/s, "
              f"largest deviation |filtered - reference| {np.linalg.norm(cmd[:, :2] - ref_h[:, :2], axis=1).max():.2f} m/s")
    if len(hb):
        dt = np.diff(t_hb, append=t_hb[-1] + np.median(np.diff(t_hb)))
        # the filter publishes NaN when it has no obstacle points (no barrier)
        print(f"  barrier h_b < 0 for {100 * np.mean(hb < 0):.1f}% of the time ({dt[hb < 0].sum():.1f} s); "
              f"min {np.nanmin(hb):.3f}, median {np.nanmedian(hb):.3f}; no barrier (NaN) {100 * np.mean(np.isnan(hb)):.1f}%")
    for label, c in (("sonar scan", c_sonar), ("particle map", c_part)):
        if len(c):
            print(f"  clearance from the {label} (radius {radius:g} m): min {c.min():+.2f} m, median {np.median(c):+.2f} m, "
                  f"< 0 in {100 * np.mean(c < 0):.1f}% of {len(c)} scans")
    if len(t_rc):
        print(f"  /{other}: {len(t_rc)} rc/out samples ({(len(t_rc) - 1) / max(t_rc[-1] - t_rc[0], 1e-9):.1f} Hz); demand range "
              f"forward [{demand[:, 1].min():+.2f}, {demand[:, 1].max():+.2f}] lateral [{demand[:, 2].min():+.2f}, {demand[:, 2].max():+.2f}] "
              f"yaw [{demand[:, 0].min():+.2f}, {demand[:, 0].max():+.2f}]  (stick = demand / {gain:g})")
    else:
        print(f"  /{other}: no {rc_t} in this bag (record with the current record_bag_dvl)")

    # ---- table ----
    cols = np.column_stack([t, ref_h, cmd, od_h, hb_h, cs_h, cp_h, dem_h[:, [1, 2, 0]]])
    header = ("t,ref_vx,ref_vy,ref_vz,ref_wz,filt_vx,filt_vy,filt_vz,filt_wz,meas_vx,meas_vy,meas_vz,meas_wz,h_b,"
              "clearance_sonar,clearance_map,"
              f"{other}_forward,{other}_lateral,{other}_yaw")
    np.savetxt(f"{bag}_report.csv", cols, delimiter=",", header=header, comments="", fmt="%.4f")

    # ---- figure ----
    panels = [("surge  v_x  [m/s]", 0), ("sway  v_y  [m/s]", 1)]
    other_panels = ([(f"/{other}  forward (+) / back (-)", 1), (f"/{other}  right (+) / left (-)", 2),
                     (f"/{other}  turn right (+) / left (-)", 0)] if len(t_rc) else [])
    has_clear = len(c_sonar) > 0 or len(c_part) > 0
    n = len(panels) + (1 if len(hb) else 0) + (1 if has_clear else 0) + len(other_panels)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.3 * n + 0.9), sharex=True)
    fig.patch.set_facecolor("white")
    for ax, (label, k) in zip(axes, panels):
        ax.plot(t, od_h[:, k], color=AQUA, linewidth=1.2, label="measured (DVL EKF)")
        ax.plot(t, ref_h[:, k], color=BLUE, linewidth=2.0, label="reference (joystick)")
        ax.plot(t, cmd[:, k], color=ORANGE, linewidth=2.0, label="filtered (safety filter)")
        style(ax, label)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    if len(hb):
        ax = axes[len(panels)]
        ax.fill_between(t_hb, hb, 0.0, where=hb < 0, color=CRITICAL, alpha=0.35, linewidth=0, interpolate=True)
        ax.plot(t_hb, hb, color=INK, linewidth=1.6)
        style(ax, "barrier  h_b")
        ax.annotate(f"h_b < 0 (inside the safety margin): {100 * np.mean(hb < 0):.1f}% of the time, min {np.nanmin(hb):.2f}",
                    xy=(0.01, 0.9), xycoords="axes fraction", fontsize=9, color=INK2)
    if has_clear:
        ax = axes[len(panels) + (1 if len(hb) else 0)]
        ax.plot(t_cp, c_part, color=MAGENTA, linewidth=2.0, label="from the particle map (what the filter uses)")
        ax.plot(t_cs, c_sonar, color=GREEN, linewidth=2.0, label="from the sonar scan (in view only)")
        style(ax, f"clearance [m]\n(nearest point - {radius:g} m)")
        ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    for ax, (label, k) in zip(axes[len(panels) + (1 if len(hb) else 0) + (1 if has_clear else 0):], other_panels):
        ax.step(t_rc, demand[:, k], where="post", color=VIOLET, linewidth=2.0)
        ax.set_ylim(-max(0.3, 1.1 * np.abs(demand).max()), max(0.3, 1.1 * np.abs(demand).max()))
        style(ax, f"{label}\nthrust demand")
    axes[-1].set_xlabel("bag time [s]", color=INK2, fontsize=9)
    title = f"{bag.split('/')[-1]}\nmr_pinchy velocity: reference vs safety filter"
    if other_panels:
        title += f"   |   /{other}: direction of its input, from rc/out (stick = demand / {gain:g})"
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{bag}_report.png", dpi=140)
    print(f"  wrote {bag}_report.png and {bag}_report.csv")


if __name__ == "__main__":
    main()
