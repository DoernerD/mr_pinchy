"""Checks of the mocap gate (no ROS nodes are started)."""
from __future__ import annotations

import math

import pytest

from mr_pinchy_interface.estimation.mocap_bridge import MocapGate, tilt, wrap, yaw_of

DT = 0.01  # s, mocap at 100 Hz
LEVEL = (0.0, 0.0, 0.0, 1.0)
FLIPPED = (1.0, 0.0, 0.0, 0.0)  # upside down: body z points up


def yaw_quat(yaw: float):
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def pitch_quat(pitch: float):
    return (0.0, math.sin(0.5 * pitch), 0.0, math.cos(0.5 * pitch))


def run(gate: MocapGate, samples) -> list:
    return [gate.accept(*sample) for sample in samples]


def cruise(n: int, t0: float = 0.0, x0: float = 0.0, speed: float = 0.2, yaw: float = 0.0, fused_yaw: float = 0.0):
    """n samples (t, p, q, fused_q) moving along x at a fixed heading."""
    return [(t0 + k * DT, (x0 + speed * k * DT, 0.0, 1.0), yaw_quat(yaw), yaw_quat(fused_yaw)) for k in range(n)]


def tracking_gate() -> MocapGate:
    """A gate that already follows a track: 20 samples of cruise() accepted."""
    gate = MocapGate(confirm=10)
    run(gate, cruise(20))
    return gate


def test_tilt_yaw_and_wrap():
    assert tilt(LEVEL) == pytest.approx(0.0) and tilt(FLIPPED) == pytest.approx(math.pi)
    assert yaw_of(yaw_quat(0.3)) == pytest.approx(0.3) and yaw_of(yaw_quat(-2.5)) == pytest.approx(-2.5)
    assert wrap(math.radians(350.0)) == pytest.approx(math.radians(-10.0))


def test_the_first_track_starts_after_confirm_agreeing_samples_whatever_the_fused_yaw():
    assert run(MocapGate(confirm=10), cruise(30, yaw=1.0, fused_yaw=0.0)[:10]) == [False] * 9 + [True]


def test_flipped_jumping_and_invalid_samples_are_dropped_and_the_track_goes_on():
    gate = MocapGate(confirm=10)
    samples = cruise(60)
    t, p, q, fused_q = zip(*samples)
    samples[30] = (t[30], p[30], FLIPPED, LEVEL)                      # flipped body
    samples[35] = (t[35], p[35], pitch_quat(math.radians(12.0)), LEVEL)  # pitched 12 deg, the AHRS says level
    samples[40] = (t[40], (5.0, 0.0, 1.0), LEVEL, LEVEL)              # 5 m away
    samples[45] = (t[45], (float("nan"), 0.0, 1.0), LEVEL, LEVEL)
    samples[50] = (t[50], p[50], yaw_quat(math.pi / 2), LEVEL)        # 90 deg turn the gyro did not see
    accepted = run(gate, samples)
    assert [k for k in range(9, 60) if not accepted[k]] == [30, 35, 40, 45, 50]
    assert dict(gate.dropped) == {"start": 9, "tilt": 1, "attitude": 1, "jump": 1, "invalid": 1, "heading": 1}


def test_a_wrong_heading_is_dropped_however_long_it_stays():
    gate = tracking_gate()
    wrong = run(gate, cruise(300, t0=20 * DT, x0=0.04, yaw=math.radians(18.0)))   # 3 s, 18 deg off the fused yaw
    assert not any(wrong)
    back = run(gate, cruise(10, t0=320 * DT, x0=0.64))                            # correct label again
    assert all(back)


def test_a_turn_the_gyro_also_saw_passes():
    gate = tracking_gate()
    turn = [(0.2 + k * DT, (0.04, 0.0, 1.0), yaw_quat(0.01 * k), yaw_quat(0.01 * (k - 3))) for k in range(1, 200)]
    assert all(run(gate, turn))   # 1 rad/s for 2 s, the fused yaw 30 ms behind


def test_the_heading_tolerance_grows_with_the_age_of_the_last_accepted_sample():
    gate = tracking_gate()   # tolerance 5 deg + 0.5 deg/s
    off = yaw_quat(math.radians(18.0))
    assert not gate.accept(10.0, (0.04, 0.0, 1.0), off, LEVEL)
    assert gate.accept(30.0, (0.04, 0.0, 1.0), off, LEVEL)


def test_a_pitched_robot_passes_when_the_fused_estimate_is_pitched_too():
    gate = tracking_gate()
    pitched = pitch_quat(math.radians(-15.0))
    assert tilt(pitched) == pytest.approx(math.radians(15.0)) and tilt(pitched, pitched) == pytest.approx(0.0, abs=1e-6)
    assert gate.accept(0.21, (0.042, 0.0, 1.0), pitched, pitch_quat(math.radians(-13.0)))


def test_without_a_fused_estimate_attitude_and_heading_are_not_checked():
    gate = tracking_gate()
    assert gate.accept(0.21, (0.042, 0.0, 1.0), yaw_quat(0.02), None)
    assert gate.accept(0.22, (0.044, 0.0, 1.0), pitch_quat(math.radians(12.0)), None)
    assert not gate.accept(0.22, (5.0, 0.0, 1.0), LEVEL, None)   # the jump check still applies
