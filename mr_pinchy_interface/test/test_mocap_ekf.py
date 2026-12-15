"""Checks for the filter math of the mocap EKF (estimation/mocap_ekf.py). Needs a sourced ROS env."""
from __future__ import annotations

import math

import numpy as np

from mr_pinchy_interface.estimation.mocap_ekf import (
    QuaternionCvEkf,
    base_link_z_axis_angle_rad,
    orientation_residual,
    quat_exp,
    quat_multiply,
    quat_normalize,
)


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def test_ekf_quaternion_helpers_use_shortest_orientation_error() -> None:
    yaw_90 = quat_exp(np.array([0.0, 0.0, math.pi / 2.0]))
    combined = quat_multiply(yaw_90, yaw_90)
    yaw_180 = quat_exp(np.array([0.0, 0.0, math.pi]))

    assert np.allclose(quat_normalize(combined), yaw_180, atol=1e-6)
    assert np.allclose(orientation_residual(yaw_90, -yaw_90), np.zeros(3), atol=1e-6)

    residual = orientation_residual(
        quat_exp(np.array([0.0, 0.0, -math.pi + 0.1])),
        quat_exp(np.array([0.0, 0.0, math.pi - 0.1])),
    )
    assert np.allclose(residual, [0.0, 0.0, 0.2], atol=1e-6)


def test_ekf_base_link_z_axis_angle_ignores_yaw_and_tracks_tilt() -> None:
    assert base_link_z_axis_angle_rad(np.array([0.0, 0.0, 0.0, 1.0])) == 0.0
    assert math.isclose(
        base_link_z_axis_angle_rad(_quat_from_rpy(0.8, 0.0, 0.0)),
        0.8,
        abs_tol=1e-6,
    )
    assert math.isclose(
        base_link_z_axis_angle_rad(_quat_from_rpy(0.0, -0.8, 0.0)),
        0.8,
        abs_tol=1e-6,
    )
    assert base_link_z_axis_angle_rad(_quat_from_rpy(0.0, 0.0, 1.2)) == 0.0


def test_quaternion_cv_ekf_rejects_pose_with_default_gates() -> None:
    ekf = QuaternionCvEkf()
    ekf.initialize(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    accepted = ekf.update(
        np.array([0.02, 0.0, 0.0]),
        quat_exp(np.array([0.0, 0.0, math.pi])),
    )

    assert not accepted
    assert np.allclose(ekf.position, np.zeros(3))
    assert np.allclose(ekf.orientation, [0.0, 0.0, 0.0, 1.0])


def test_quaternion_cv_ekf_estimates_constant_velocity_motion() -> None:
    ekf = QuaternionCvEkf(
        position_std=0.01,
        orientation_std=0.01,
        linear_accel_std=0.2,
        angular_accel_std=0.2,
    )
    linear_velocity = np.array([0.4, -0.2, 0.1], dtype=float)
    angular_velocity = np.array([0.0, 0.0, 0.3], dtype=float)
    dt = 0.05

    ekf.initialize(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    for step in range(1, 101):
        t = step * dt
        ekf.predict(dt)
        ekf.update(linear_velocity * t, quat_exp(angular_velocity * t))

    assert np.allclose(ekf.position, linear_velocity * 5.0, atol=0.02)
    assert np.allclose(ekf.linear_velocity, linear_velocity, atol=0.03)
    assert np.allclose(ekf.angular_velocity, angular_velocity, atol=0.03)
    orientation_error = orientation_residual(quat_exp(angular_velocity * 5.0), ekf.orientation)
    assert np.linalg.norm(orientation_error) < 0.02


def test_quaternion_cv_ekf_fuses_body_gyro_as_world_angular_velocity() -> None:
    ekf = QuaternionCvEkf(gyro_std=0.01)
    yaw_90 = _quat_from_rpy(0.0, 0.0, math.pi / 2.0)
    ekf.initialize(np.zeros(3), yaw_90)

    accepted = ekf.update_body_angular_velocity(np.array([0.4, 0.0, 0.0]))

    assert accepted
    assert np.allclose(ekf.angular_velocity, [0.0, 0.4, 0.0], atol=0.01)
    assert np.allclose(ekf.body_angular_velocity(), [0.4, 0.0, 0.0], atol=0.01)


def test_quaternion_cv_ekf_rejects_body_gyro_outlier() -> None:
    ekf = QuaternionCvEkf(gyro_std=0.01)
    ekf.initialize(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    accepted = ekf.update_body_angular_velocity(np.array([3.0, 0.0, 0.0]))

    assert not accepted
    assert np.allclose(ekf.angular_velocity, np.zeros(3))


def test_quaternion_cv_ekf_rejects_full_pose_on_absurd_orientation_outlier() -> None:
    ekf = QuaternionCvEkf()
    ekf.initialize(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    accepted = ekf.update(
        np.array([0.02, 0.0, 0.0]),
        quat_exp(np.array([0.0, 0.0, math.pi])),
    )

    assert not accepted
    orientation_error = orientation_residual(
        np.array([0.0, 0.0, 0.0, 1.0]),
        ekf.orientation,
    )
    assert np.linalg.norm(orientation_error) < 1e-6
    assert np.allclose(ekf.position, np.zeros(3))


def test_quaternion_cv_ekf_rejects_absolute_z_axis_outlier() -> None:
    ekf = QuaternionCvEkf()
    tilted_orientation = _quat_from_rpy(0.8, 0.0, 0.0)
    ekf.initialize(np.zeros(3), tilted_orientation)

    accepted = ekf.update(
        np.array([0.02, 0.0, 0.0]),
        tilted_orientation,
    )

    assert not accepted
    assert np.allclose(ekf.position, np.zeros(3))
    assert np.allclose(ekf.orientation, tilted_orientation)


def test_quaternion_cv_ekf_predict_rollback_on_z_axis_violation() -> None:
    """Predict step must not drift orientation past the z-axis safety threshold."""
    ekf = QuaternionCvEkf(max_base_link_z_axis_angle_rad=0.4)
    ekf.initialize(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    ekf.angular_velocity = np.array([10.0, 0.0, 0.0])
    orientation_before = ekf.orientation.copy()
    position_before = ekf.position.copy()

    ekf.predict(0.1)

    assert np.allclose(ekf.orientation, orientation_before)
    assert np.allclose(ekf.position, position_before)


def test_quaternion_cv_ekf_gyro_update_rollback_on_z_axis_violation() -> None:
    """Gyro update must not push orientation past the z-axis safety threshold."""
    ekf = QuaternionCvEkf(
        max_base_link_z_axis_angle_rad=0.4,
        gyro_std=0.01,
        angular_accel_std=50.0,
        max_gyro_innovation_rad_s=100.0,
    )
    ekf.initialize(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    ekf.predict(1.0)

    orientation_before = ekf.orientation.copy()
    accepted = ekf.update_body_angular_velocity(np.array([20.0, 0.0, 0.0]))

    z_angle = base_link_z_axis_angle_rad(ekf.orientation)
    assert z_angle <= 0.4 + 1e-9
    if not accepted:
        assert np.allclose(ekf.orientation, orientation_before)


def test_quaternion_cv_ekf_pose_update_rollback_on_z_axis_violation() -> None:
    """Pose update correction must not push orientation past the z-axis threshold."""
    ekf = QuaternionCvEkf(
        max_base_link_z_axis_angle_rad=0.4,
        max_orientation_innovation_rad=100.0,
    )
    slightly_tilted = _quat_from_rpy(0.35, 0.0, 0.0)
    ekf.initialize(np.zeros(3), slightly_tilted)
    ekf.covariance[6:9, 6:9] = np.eye(3) * 100.0

    push_over = _quat_from_rpy(0.39, 0.0, 0.0)
    orientation_before = ekf.orientation.copy()
    accepted = ekf.update(np.zeros(3), push_over)

    z_angle = base_link_z_axis_angle_rad(ekf.orientation)
    assert z_angle <= 0.4 + 1e-9
    if not accepted:
        assert np.allclose(ekf.orientation, orientation_before)
