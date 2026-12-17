"""Reference trajectories and the tracking law of trajectory_tracker (no ROS in this file).

A shape is defined in a local frame anchored at the pose where tracking starts: origin at
the start position, x along the start heading, y to the right, z down (the odometry frame
is z-down, the body frame is FRD); yaw is measured from the start heading, clockwise seen
from above. Every shape starts and ends at rest at the origin, and `sample(t)` keeps
returning the end point after `duration`, so the robot holds it.

    hold     stay at the start pose
    line     `size` m straight ahead and back
    square   side `size`; starts at the middle of the front edge, goes right first, so the
             square lies behind the start; stops at every corner
    eight    x = size sin(s), y = size/2 sin(2s); starts at the crossing, long axis ahead

Heading reference: the start heading ("fixed"), or the direction of travel ("path"). With
"path" the robot turns on the spot where the direction jumps: before leaving (the eight
leaves the crossing at 45 deg), at the corners of the square and at the far end of the line.
"""
from __future__ import annotations

import math

import numpy as np

SHAPES = ("hold", "line", "square", "eight")
HEADINGS = ("fixed", "path")
TURN_RATE = 0.2    # rad/s, turns on the spot
TURN_ACCEL = 0.1   # rad/s^2


def _ramp_time(distance: float, v_max: float, a_max: float) -> float:
    """Acceleration time of a rest-to-rest move; shorter than v_max / a_max on short moves."""
    return min(v_max / a_max, math.sqrt(distance / a_max))


def trapezoid_duration(distance: float, v_max: float, a_max: float) -> float:
    t_a = _ramp_time(distance, v_max, a_max)
    return 2.0 * t_a + (distance - a_max * t_a**2) / v_max


def trapezoid(t: float, distance: float, v_max: float, a_max: float) -> tuple[float, float]:
    """Travelled distance and speed at time t of a rest-to-rest move over `distance`:
    accelerate at a_max, cruise at v_max, brake at a_max."""
    t_a = _ramp_time(distance, v_max, a_max)
    duration = trapezoid_duration(distance, v_max, a_max)
    if t <= 0.0:
        return 0.0, 0.0
    if t >= duration:
        return distance, 0.0
    if t < t_a:
        return 0.5 * a_max * t**2, a_max * t
    if t > duration - t_a:
        return distance - 0.5 * a_max * (duration - t) ** 2, a_max * (duration - t)
    v = a_max * t_a
    return 0.5 * a_max * t_a**2 + v * (t - t_a), v


class Polyline:
    """Straight legs between waypoints (N, 3); each leg is a rest-to-rest move. With
    face_path the robot first turns on the spot to face the leg."""

    def __init__(self, waypoints, speed: float, accel: float, face_path: bool = False) -> None:
        waypoints = np.asarray(waypoints, dtype=float)
        self.end = waypoints[-1]
        self.speed, self.accel = speed, accel
        # A segment either turns on the spot or moves: (position, yaw, direction, length, turn angle).
        self.segments = []
        yaw = 0.0
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            length = float(np.linalg.norm(b - a))
            direction = (b - a) / length
            if face_path:
                turn = math.remainder(math.atan2(direction[1], direction[0]) - yaw, math.tau)
                self.segments.append((a, yaw, np.zeros(3), 0.0, turn))
                yaw += turn
            self.segments.append((a, yaw, direction, length, 0.0))
        self.end_yaw = yaw
        self.length = sum(segment[3] for segment in self.segments)
        durations = [trapezoid_duration(length, speed, accel) + trapezoid_duration(abs(turn), TURN_RATE, TURN_ACCEL)
                     for _, _, _, length, turn in self.segments]
        self.t_start = np.concatenate([[0.0], np.cumsum(durations)])
        self.duration = float(self.t_start[-1])

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Position, velocity, yaw and yaw rate at time t."""
        if t >= self.duration:
            return self.end.copy(), np.zeros(3), self.end_yaw, 0.0
        i = max(int(np.searchsorted(self.t_start, t, side="right")) - 1, 0)
        position, yaw, direction, length, turn = self.segments[i]
        s, v = trapezoid(t - self.t_start[i], length, self.speed, self.accel)
        angle, rate = trapezoid(t - self.t_start[i], abs(turn), TURN_RATE, TURN_ACCEL)
        return position + s * direction, v * direction, yaw + math.copysign(angle, turn), math.copysign(rate, turn)


class FigureEight:
    """x = size sin(s), y = size/2 sin(2s); the phase s runs from rest to rest over the laps.
    With face_path the robot first turns on the spot to 45 deg, the direction at the crossing."""

    def __init__(self, size: float, speed: float, accel: float, laps: int, face_path: bool = False) -> None:
        self.size, self.face_path = size, face_path
        fastest = size * math.sqrt(2.0)  # |dp/ds| at the crossing, its largest value
        self._phase = (2.0 * math.pi * laps, speed / fastest, accel / fastest)
        self._turn = math.pi / 4 if face_path else 0.0
        self._t_turn = trapezoid_duration(self._turn, TURN_RATE, TURN_ACCEL)
        self.duration = self._t_turn + trapezoid_duration(*self._phase)

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Position, velocity, yaw and yaw rate at time t."""
        s, s_dot = trapezoid(t - self._t_turn, *self._phase)
        dx, dy = math.cos(s), math.cos(2.0 * s)                 # dp/ds divided by size
        ddx, ddy = -math.sin(s), -2.0 * math.sin(2.0 * s)
        p = self.size * np.array([math.sin(s), 0.5 * math.sin(2.0 * s), 0.0])
        v = self.size * s_dot * np.array([dx, dy, 0.0])
        if not self.face_path:
            return p, v, 0.0, 0.0
        if t < self._t_turn:
            return p, v, *trapezoid(t, self._turn, TURN_RATE, TURN_ACCEL)
        return p, v, math.atan2(dy, dx), s_dot * (dx * ddy - dy * ddx) / (dx * dx + dy * dy)


def make_trajectory(shape: str, size: float, speed: float, accel: float, laps: int = 1, heading: str = "fixed"):
    """`speed` is the top speed along the path (m/s), `accel` the ramp (m/s^2)."""
    if heading not in HEADINGS:
        raise ValueError(f"heading must be one of {HEADINGS}, got '{heading}'")
    face_path = heading == "path"
    origin = [0.0, 0.0, 0.0]
    if shape == "hold":
        return Polyline([origin], speed, accel)
    if shape == "line":
        return Polyline([origin] + [[size, 0.0, 0.0], origin] * laps, speed, accel, face_path)
    if shape == "square":
        h = 0.5 * size
        corners = [[0.0, h, 0.0], [-size, h, 0.0], [-size, -h, 0.0], [0.0, -h, 0.0]]
        return Polyline([origin] + corners * laps + [origin], speed, accel, face_path)
    if shape == "eight":
        return FigureEight(size, speed, accel, laps, face_path)
    raise ValueError(f"shape must be one of {SHAPES}, got '{shape}'")


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def tracking_command(p_ref, v_ref, yaw_ref, yaw_rate_ref, p, yaw, kp, k_yaw, v_max, r_max) -> tuple[np.ndarray, float]:
    """Body velocity command [surge, sway, heave] (m/s) and yaw rate (rad/s).

    Reference velocity plus proportional position feedback, rotated into the body frame by
    the yaw (roll and pitch are taken as zero); reference yaw rate plus proportional
    heading feedback. p_ref, v_ref and p are in the odometry frame; kp is [x, y, z] (1/s).
    The horizontal speed is limited to v_max with its direction kept, the heave to v_max,
    the yaw rate to r_max.
    """
    nu = rot_z(yaw).T @ (np.asarray(v_ref) + np.asarray(kp) * (np.asarray(p_ref) - np.asarray(p)))
    nu[:2] *= min(1.0, v_max / max(float(np.linalg.norm(nu[:2])), 1e-9))
    nu[2] = float(np.clip(nu[2], -v_max, v_max))
    r = float(np.clip(yaw_rate_ref + k_yaw * math.remainder(yaw_ref - yaw, math.tau), -r_max, r_max))
    return nu, r
