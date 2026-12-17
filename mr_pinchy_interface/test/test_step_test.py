"""Checks of the step sequence and of the first-order fit (no ROS nodes are started)."""
from __future__ import annotations

import numpy as np
import pytest

from mr_pinchy_interface.bag_tools.step_fit import (
    DT,
    dead_band,
    find_steps,
    first_order_response,
    fit_first_order,
    simc_gains,
)
from mr_pinchy_interface.control.low_level_twist_controller import dead_band_offset, thruster_dead_band_offset
from mr_pinchy_interface.control.stick_step_test import step_sequence, step_start, stick_at


def sequence_sticks(steps, dt=DT):
    return np.array([stick_at(steps, t) for t in np.arange(0.0, steps[-1][0], dt)])


def test_sequence_is_one_axis_at_a_time_in_doublets():
    steps = step_sequence(["surge", "yaw"], [0.2, 0.6], on_sec=5.0, off_sec=3.0)
    assert steps[-1][0] == pytest.approx(2 * 2 * 16.0)
    assert stick_at(steps, steps[-1][0]) is None  # over
    u = sequence_sticks(steps)
    assert np.all(np.count_nonzero(u, axis=1) <= 1) and np.all(u[:, 1] == 0.0)  # sway is not in this sequence
    assert np.allclose(u.sum(axis=0), 0.0)  # every +A is followed by the same -A
    assert [stick_at(steps, t)[0] for t in (1.0, 6.0, 9.0, 14.0, 17.0)] == [0.2, 0.0, -0.2, 0.0, 0.6]
    assert stick_at(steps, 33.0)[2] == 0.2  # yaw follows surge


def test_step_start_gives_where_to_resume():
    steps = step_sequence(["surge"], [0.2, 0.6], on_sec=5.0, off_sec=3.0)
    assert step_start(steps, 0.0) == (1, 0.0)
    assert step_start(steps, 4.9) == (1, 0.0)
    assert step_start(steps, 12.0) == (3, 8.0)       # interrupted in the -0.2 step, which starts at 8 s
    assert np.array_equal(stick_at(steps, step_start(steps, 12.0)[1]), [-0.2, 0.0, 0.0])
    assert step_start(steps, 31.9) == (8, 29.0)
    assert step_start(steps, 100.0)[0] == 8          # past the end: still the last step


def test_find_steps_recovers_the_sequence():
    steps = step_sequence(["surge", "sway", "yaw"], [0.2, 0.6], on_sec=5.0, off_sec=3.0)
    found = find_steps(sequence_sticks(steps))
    assert len(found) == 3 * 2 * 2
    assert [axis for _, _, axis in found] == [0] * 4 + [1] * 4 + [2] * 4
    assert all((end - start) * DT == pytest.approx(5.0, abs=DT) for start, end, _ in found)


@pytest.mark.parametrize("K, tau, delay, width, offset",
                         [(0.2, 1.0, 0.3, 0.0, 0.0), (0.31, 1.2, 0.35, 0.3, -0.02), (0.55, 0.6, 0.15, 0.1, 0.01)])
def test_fit_recovers_a_first_order_response_with_delay_dead_band_and_offset(K, tau, delay, width, offset):
    u = sequence_sticks(step_sequence(["surge"], [0.1, 0.2, 0.4, 0.6, 0.8], on_sec=5.0, off_sec=3.0))[:, 0]
    rng = np.random.default_rng(0)
    v = K * first_order_response(dead_band(u, width), tau, delay) + offset + rng.normal(0.0, 0.01, len(u))  # DVL-like noise
    model = fit_first_order(u, v)
    assert model["K"] == pytest.approx(K, rel=0.08)
    assert model["tau"] == pytest.approx(tau, abs=0.2)
    assert model["delay"] == pytest.approx(delay, abs=0.1)
    assert model["dead_band"] == pytest.approx(width, abs=0.04)
    assert model["offset"] == pytest.approx(offset, abs=0.005)


def test_dead_band():
    assert np.allclose(dead_band(np.array([-0.8, -0.2, 0.0, 0.1, 0.5]), 0.3), [-0.5, 0.0, 0.0, 0.0, 0.2])


def test_simc_gains():
    gains = simc_gains(K=0.2, tau=1.0, delay=0.4)
    assert gains["kp"] == pytest.approx(1.0 / (0.2 * 1.2))        # tau_c = 2 * delay
    assert gains["ki"] == pytest.approx(gains["kp"] / 1.0)        # integral time = tau
    assert gains["kff"] == pytest.approx(5.0) and gains["kff_accel"] == pytest.approx(5.0)
    slow = simc_gains(K=0.2, tau=1.0, delay=0.4, tau_c=1.5)
    assert slow["kp"] < gains["kp"]  # a larger closed-loop time constant gives a gentler controller
    assert simc_gains(K=0.2, tau=1.0, delay=0.0) == simc_gains(K=0.2, tau=1.0, delay=0.3)  # delay floor


def test_dead_band_offset_inverts_the_dead_band():
    ff = np.array([0.3, -0.4, 0.6])
    assert np.allclose(dead_band(ff + dead_band_offset(ff, 0.25, blend=0.1), 0.25), ff)   # beyond the blend: exact inverse
    assert np.allclose(dead_band_offset(np.array([0.0, 0.01, -0.05]), 0.25, blend=0.1), [0.0, 0.025, -0.125])  # fades in, no jump


THRUSTER_MIX = np.array([[1, -1], [1, 1], [1, 1], [1, -1]])  # thrusters x (surge, sway), as ArduSub mixes them


@pytest.mark.parametrize("surge, sway", [(0.4, 0.0), (0.0, -0.4), (0.5, 0.05), (0.3, 0.3), (-0.6, 0.2)])
def test_thruster_offset_gives_the_wanted_surge_and_sway(surge, sway):
    width = 0.25
    stick = np.array([surge, sway]) + thruster_dead_band_offset(surge, sway, width, blend=0.01)
    thrust = dead_band(THRUSTER_MIX @ stick, width)
    assert np.allclose(THRUSTER_MIX.T @ thrust / 4.0, [surge, sway])


def test_thruster_offset_leaves_a_small_sway_alone_while_surging():
    for sway in (0.01, -0.01):   # no kick of the sway stick when a small sway feedforward changes sign
        surge_offset, sway_offset = thruster_dead_band_offset(0.4, sway, 0.25, blend=0.1)
        assert surge_offset == pytest.approx(0.25) and sway_offset == pytest.approx(0.0)
