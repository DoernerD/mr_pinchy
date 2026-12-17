#!/usr/bin/env python3
"""Stick -> velocity model and controller gains from a bag of stick_step_test.

    ros2 run mr_pinchy_interface step_fit <bag_dir>

Per axis (surge, sway, yaw) it fits a first-order response with delay behind a dead band,

    tau * dv/dt + v = K * dz(u(t - delay)) + offset,     dz(u) = sign(u) * max(|u| - dead band, 0),

where u is the stick as a fraction of full stick and the offset is the velocity at neutral
stick (a steady drift). Dead band, tau and delay are tried on a grid; K and the offset
follow by least squares. It prints

  steps    each held stick step with the velocity it settled at on all three axes
           (own axis: shows the dead band and the drift; other axes: coupling)
  model    dead band, K, tau, delay, offset and the rms difference between model and measurement
  gains    PI gains by the SIMC rule for a closed-loop time constant tau_c = 2 * delay:
           kp = tau / (K (tau_c + delay)),  ki = kp / min(tau, 4 (tau_c + delay)),
           feedforward kff = 1 / K and acceleration feedforward tau / K; the delay is taken
           as at least 0.3 s, since the steps do not pin down shorter ones
           (stick fraction per m/s or rad/s, for the stick without its dead band)

The surge and sway dead bands come from the thrusters, which ArduSub drives with surge + sway
and surge - sway: a step on one axis shows the band, but it is gone on that axis while the
other one is in use. low_level_twist_controller compensates it per thruster pair for that reason.

and writes <bag>_steps.png. Any stretch of open-loop stick input counts, also driving by
hand with stick_step_test; do not feed it bags recorded with a velocity controller in the loop.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

from mr_pinchy_interface.bag_tools.bag_report import BLUE, INK, INK2, ORANGE, read, style

ODOM, STICK = "/pinchy/odometry/filtered", "/pinchy/mavros/manual_control/send"
DT = 0.05              # s, common time base
AXES = ("surge", "sway", "yaw")
UNITS = ("m/s", "m/s", "rad/s")
MIN_STEP = 3.0         # s a stick value is held to count as a step
SETTLED = 1.5          # s at the end of a step averaged as its settled velocity
MIN_DELAY = 0.3        # s, smallest delay the gains are computed for (see simc_gains)


def first_order_response(u: np.ndarray, tau: float, delay: float, dt: float = DT) -> np.ndarray:
    """u delayed by `delay` and passed through a unit-gain first-order lag with time constant tau."""
    shift = int(round(delay / dt))
    delayed = np.concatenate([np.full(shift, u[0]), u[:len(u) - shift]])
    a = np.exp(-dt / tau)
    return lfilter([0.0, 1.0 - a], [1.0, -a], delayed)


def dead_band(u: np.ndarray, width: float) -> np.ndarray:
    """Stick with the dead band taken out: zero inside +-width, shifted towards zero outside."""
    return np.sign(u) * np.maximum(np.abs(u) - width, 0.0)


def fit_first_order(u: np.ndarray, v: np.ndarray, dt: float = DT, taus=np.arange(0.2, 3.01, 0.1),
                    delays=np.arange(0.0, 0.81, DT), widths=np.arange(0.0, 0.51, 0.02)) -> dict:
    """K, tau, delay, dead band and offset of tau dv/dt + v = K dz(u(t - delay)) + offset
    with the smallest output error."""
    best = None
    v_mean = v.mean()
    for width in widths:
        if np.abs(u).max() <= width:
            break
        w = dead_band(u, width)
        for delay in delays:
            for tau in taus:
                x = first_order_response(w, tau, delay, dt)
                xc = x - x.mean()
                gain = float(xc @ (v - v_mean) / max(xc @ xc, 1e-12))
                offset = float(v_mean - gain * x.mean())
                cost = float(np.mean((v - gain * x - offset) ** 2))
                if best is None or cost < best["cost"]:
                    best = {"K": gain, "tau": float(tau), "delay": float(delay), "dead_band": float(width),
                            "offset": offset, "cost": cost}
    best["rms"] = best.pop("cost") ** 0.5
    return best


def simc_gains(K: float, tau: float, delay: float, tau_c: float | None = None) -> dict:
    """PI gains by the SIMC rule; tau_c is the wanted closed-loop time constant (default 2 * delay)."""
    # The steps do not resolve short delays (the fit error is nearly flat in the delay, which trades
    # against tau), while the gains grow as 1 / delay. A floor keeps them on the safe side.
    delay = max(delay, MIN_DELAY)
    tau_c = 2.0 * delay if tau_c is None else tau_c
    kp = tau / (K * (tau_c + delay))
    return {"kp": kp, "ki": kp / min(tau, 4.0 * (tau_c + delay)), "kff": 1.0 / K, "kff_accel": tau / K}


def find_steps(u: np.ndarray) -> list[tuple[int, int, int]]:
    """Stretches (start, end, axis) where one stick is held at a nonzero value for MIN_STEP and the others are zero."""
    steps, start = [], 0
    for k in range(1, len(u) + 1):
        if k == len(u) or not np.allclose(u[k], u[start], atol=0.005):
            active = np.flatnonzero(np.abs(u[start]) > 0.005)
            if len(active) == 1 and (k - start) * DT >= MIN_STEP:
                steps.append((start, k, int(active[0])))
            start = k
    return steps


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bag = sys.argv[1].rstrip("/")
    data = read(bag, [ODOM, STICK])
    if not data[ODOM] or not data[STICK]:
        sys.exit(f"{bag}: needs {ODOM} and {STICK}")
    odom = np.array([(t, m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z) for t, m in data[ODOM]])
    stick = np.array([(t, m.x, m.y, m.r) for t, m in data[STICK]])
    t = np.arange(max(odom[0, 0], stick[0, 0]), min(odom[-1, 0], stick[-1, 0]), DT)
    v = np.column_stack([np.interp(t, odom[:, 0], odom[:, k]) for k in (1, 2, 3)])
    latest = np.clip(np.searchsorted(stick[:, 0], t, side="right") - 1, 0, None)  # sticks are held, not interpolated
    u = stick[latest, 1:] / 1000.0

    steps = find_steps(u)
    print(f"{bag.split('/')[-1]}: {t[-1] - t[0]:.0f} s, {len(steps)} steps")
    print("  steps: stick -> settled velocity [surge m/s, sway m/s, yaw rad/s]")
    settled = []
    for start, end, axis in steps:
        mean = v[end - int(SETTLED / DT):end].mean(axis=0)
        settled.append((axis, u[start, axis], mean[axis]))
        print(f"    {AXES[axis]:5s} {u[start, axis]:+.2f} for {(end - start) * DT:4.1f} s -> "
              f"[{mean[0]:+.3f}, {mean[1]:+.3f}, {mean[2]:+.3f}]")

    fig, axes = plt.subplots(3, 2, figsize=(13, 8), gridspec_kw={"width_ratios": (2.2, 1.0)})
    print("  model, and gains for the stick without its dead band (kp, ki, kff, acceleration feedforward):")
    for k, (name, unit) in enumerate(zip(AXES, UNITS)):
        if not any(axis == k for _, _, axis in steps):
            print(f"    {name:5s} no steps")
            continue
        model = fit_first_order(u[:, k], v[:, k])
        gains = simc_gains(model["K"], model["tau"], model["delay"])
        few = "" if sum(axis == k for _, _, axis in steps) >= 4 else "   (fewer than 4 steps on this axis: not reliable)"
        print(f"    {name:5s} dead band {model['dead_band']:.2f}, K {model['K']:.3f} {unit} per unit stick beyond it, "
              f"tau {model['tau']:.2f} s, delay {model['delay']:.2f} s, offset {model['offset']:+.3f} {unit}, "
              f"rms {model['rms']:.3f}{few}")
        print(f"          ->  kp {gains['kp']:.1f}, ki {gains['ki']:.1f}, kff {gains['kff']:.2f} (1/{model['K']:.3f}), "
              f"accel ff {gains['kff_accel']:.1f}")

        axes[k, 0].plot(t - t[0], v[:, k], color=BLUE, linewidth=1.2, label="measured")
        response = first_order_response(dead_band(u[:, k], model["dead_band"]), model["tau"], model["delay"])
        axes[k, 0].plot(t - t[0], model["K"] * response + model["offset"], color=ORANGE, linewidth=1.5, label="model")
        style(axes[k, 0], f"{name} [{unit}]")
        axes[k, 0].legend(frameon=False, fontsize=8, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.98))
        own = np.array([(amplitude, value) for axis, amplitude, value in settled if axis == k])
        if len(own):
            axes[k, 1].plot(own[:, 0], own[:, 1], "o", color=BLUE, markersize=5, label="settled")
        span = np.linspace(-1.0, 1.0, 201) * max(0.1, np.abs(u[:, k]).max())
        axes[k, 1].plot(span, model["K"] * dead_band(span, model["dead_band"]) + model["offset"], color=ORANGE,
                        linewidth=1.5, label=f"dead band {model['dead_band']:.2f}, K {model['K']:.3f}")
        style(axes[k, 1], f"{name} [{unit}]")
        axes[k, 1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[2, 0].set_xlabel("time [s]", color=INK2, fontsize=9)
    axes[2, 1].set_xlabel("stick [fraction of full]", color=INK2, fontsize=9)
    fig.suptitle(f"{bag.split('/')[-1]}: stick -> velocity, first order with delay behind a dead band", x=0.01, ha="left",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{bag}_steps.png", dpi=140)
    print(f"  wrote {bag}_steps.png")


if __name__ == "__main__":
    main()
