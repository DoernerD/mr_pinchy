"""Checks of the reference shapes and the tracking law (pure numpy, no ROS)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from mr_pinchy_interface.control.trajectory import (
    HEADINGS,
    SHAPES,
    TURN_RATE,
    make_trajectory,
    rot_z,
    tracking_command,
    trapezoid,
    trapezoid_duration,
)

SPEED, ACCEL = 0.1, 0.05


@pytest.mark.parametrize("distance", [0.01, 0.2, 3.0])  # the short moves stay below the top speed
def test_trapezoid_is_rest_to_rest_within_limits(distance):
    duration = trapezoid_duration(distance, SPEED, ACCEL)
    t = np.linspace(0.0, duration, 2001)
    s, v = np.array([trapezoid(ti, distance, SPEED, ACCEL) for ti in t]).T
    assert s[0] == 0.0 and v[0] == 0.0
    assert s[-1] == pytest.approx(distance) and v[-1] == pytest.approx(0.0)
    assert v.max() <= SPEED + 1e-9
    assert np.abs(np.diff(v) / np.diff(t)).max() <= ACCEL + 1e-6
    assert np.allclose(np.diff(s) / np.diff(t), 0.5 * (v[1:] + v[:-1]), atol=1e-6)  # v is ds/dt


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("heading", HEADINGS)
@pytest.mark.parametrize("laps", [1, 2])
def test_shape_starts_and_ends_at_rest_at_the_origin(shape, heading, laps):
    trajectory = make_trajectory(shape, 1.0, SPEED, ACCEL, laps, heading)
    for t in (0.0, trajectory.duration, trajectory.duration + 10.0):
        p, v, _, yaw_rate = trajectory.sample(t)
        assert np.allclose(p, 0.0, atol=1e-9) and np.allclose(v, 0.0, atol=1e-9) and yaw_rate == pytest.approx(0.0)
    assert trajectory.sample(0.0)[2] == 0.0  # the heading reference starts at the start heading


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("heading", HEADINGS)
def test_rates_are_the_derivatives_and_within_limits(shape, heading):
    trajectory = make_trajectory(shape, 1.0, SPEED, ACCEL, 1, heading)
    dt = 1e-4
    for t in np.linspace(0.5, max(trajectory.duration, 1.0) - 0.5, 300):
        p, v, yaw, yaw_rate = trajectory.sample(t)
        p_next, _, yaw_next, _ = trajectory.sample(t + dt)
        p_prev, _, yaw_prev, _ = trajectory.sample(t - dt)
        assert np.allclose((p_next - p_prev) / (2 * dt), v, atol=1e-4)
        assert math.remainder(yaw_next - yaw_prev, math.tau) / (2 * dt) == pytest.approx(yaw_rate, abs=1e-3)
        assert np.linalg.norm(v) <= SPEED + 1e-9
        assert abs(yaw_rate) <= 0.25  # well inside the tracker's yaw rate limit at this size and speed


@pytest.mark.parametrize("shape", SHAPES)
def test_fixed_heading_stays_at_the_start_heading(shape):
    trajectory = make_trajectory(shape, 1.0, SPEED, ACCEL, 1, "fixed")
    for t in np.linspace(0.0, trajectory.duration, 50):
        assert trajectory.sample(t)[2:] == (0.0, 0.0)


@pytest.mark.parametrize("shape", ["line", "square", "eight"])
def test_path_heading_faces_the_direction_of_travel_and_turns_on_the_spot(shape):
    fixed = make_trajectory(shape, 1.0, SPEED, ACCEL, 1, "fixed")
    trajectory = make_trajectory(shape, 1.0, SPEED, ACCEL, 1, "path")
    assert trajectory.duration > fixed.duration  # the turns take time
    for t in np.linspace(0.0, trajectory.duration, 2000):
        _, v, yaw, yaw_rate = trajectory.sample(t)
        if np.linalg.norm(v) > 1e-6:
            assert math.remainder(yaw - math.atan2(v[1], v[0]), math.tau) == pytest.approx(0.0, abs=1e-6)
        if shape != "eight" and abs(yaw_rate) > 1e-9:  # polylines: turning and moving never overlap
            assert np.linalg.norm(v) == 0.0 and abs(yaw_rate) <= TURN_RATE + 1e-9


def test_square_goes_right_first_and_lies_behind_the_start():
    trajectory = make_trajectory("square", 1.2, SPEED, ACCEL, 1)
    v = trajectory.sample(2.0)[1]
    assert v[1] > 0.0 and v[0] == 0.0  # y is to the right
    points = np.array([trajectory.sample(t)[0] for t in np.linspace(0.0, trajectory.duration, 500)])
    assert points[:, 0].min() == pytest.approx(-1.2, abs=1e-6) and points[:, 0].max() <= 1e-9
    assert points[:, 1].min() == pytest.approx(-0.6, abs=1e-6) and points[:, 1].max() == pytest.approx(0.6, abs=1e-6)


def test_square_with_path_heading_turns_right_at_every_corner():
    trajectory = make_trajectory("square", 1.0, SPEED, ACCEL, 1, "path")
    assert trajectory.end_yaw == pytest.approx(2.5 * math.pi)  # five quarter turns to the right


@pytest.mark.parametrize("laps", [1, 2])
@pytest.mark.parametrize("heading", HEADINGS)
def test_polyline_path_lengths(laps, heading):
    assert make_trajectory("square", 1.2, SPEED, ACCEL, laps, heading).length == pytest.approx(4 * 1.2 * laps)
    assert make_trajectory("line", 1.5, SPEED, ACCEL, laps, heading).length == pytest.approx(2 * 1.5 * laps)


def test_eight_extent():
    trajectory = make_trajectory("eight", 1.0, SPEED, ACCEL, 1)
    points = np.array([trajectory.sample(t)[0] for t in np.linspace(0.0, trajectory.duration, 2000)])
    assert np.abs(points[:, 0]).max() == pytest.approx(1.0, abs=1e-3)
    assert np.abs(points[:, 1]).max() == pytest.approx(0.5, abs=1e-3)


def test_unknown_shape_or_heading_is_rejected():
    with pytest.raises(ValueError):
        make_trajectory("circle", 1.0, SPEED, ACCEL)
    with pytest.raises(ValueError):
        make_trajectory("eight", 1.0, SPEED, ACCEL, 1, "tangent")


def test_tracking_command_rotates_into_the_body_frame():
    # Robot faces +y of the odometry frame (yaw 90 deg); the reference moves along +x.
    yaw = math.pi / 2
    nu, r = tracking_command([0, 0, 0], [0.1, 0, 0], yaw, 0.0, [0, 0, 0], yaw, [0.4] * 3, 0.5, 0.15, 0.3)
    assert np.allclose(nu, [0.0, -0.1, 0.0], atol=1e-12)  # +x of odom is to the robot's left
    assert r == 0.0


def test_tracking_command_feedback_signs():
    # Reference 0.1 m ahead, 0.1 m to the right, 0.1 m deeper, heading 0.2 rad to the right, turning right.
    nu, r = tracking_command([0.1, 0.1, 0.1], [0, 0, 0], 0.2, 0.05, [0, 0, 0], 0.0, [0.4] * 3, 0.5, 0.15, 0.3)
    assert np.allclose(nu, [0.04, 0.04, 0.04]) and r == pytest.approx(0.05 + 0.1)


def test_tracking_command_limits_keep_the_direction():
    nu, r = tracking_command([3.0, 4.0, 5.0], [0, 0, 0], 3.0, 0.0, [0, 0, 0], -3.0, [1.0] * 3, 1.0, 0.15, 0.3)
    assert np.linalg.norm(nu[:2]) == pytest.approx(0.15)
    # Yaw -3 rad: the offset (3, 4) of the odometry frame, seen from the body, keeps its length ratio.
    expected = rot_z(-3.0).T @ np.array([3.0, 4.0, 0.0])
    assert np.allclose(nu[:2] / 0.15, expected[:2] / 5.0)
    assert nu[2] == pytest.approx(0.15)
    assert r == pytest.approx(-0.283, abs=1e-3)  # from -3 to 3 rad is 0.283 rad the short way round
    assert tracking_command([0] * 3, [0] * 3, 0.0, 5.0, [0] * 3, 0.0, [1.0] * 3, 1.0, 0.15, 0.3)[1] == 0.3
