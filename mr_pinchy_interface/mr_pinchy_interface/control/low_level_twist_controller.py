#!/usr/bin/env python3
"""Low-level twist controller: body velocity command (TwistStamped) -> ArduSub sticks (ManualControl).

Per axis: feedforward + PI on the velocity error.

    feedforward   inverse of the fitted response tau * dv/dt + v = K * stick:
                  ff = (ref + tau * d(ref)/dt) / K, plus an offset that lifts it out of the dead band
    feedback      kp * error + ki * integral(error), added as it is

Surge and sway: the dead-band offset follows the feedforward only. Driven by the feedback
as well, it made the sticks oscillate in the tank: a thruster's dead band disappears while
another axis or ArduSub's yaw control already uses that thruster, and the offset then acts
as extra loop gain. For the same reason the offset is worked out per thruster pair: ArduSub
feeds one diagonal pair with surge + sway and the other with surge - sway.

Yaw: the r stick asks ArduSub for a yaw rate, and its dead band is ArduSub's own input dead
zone, so it is there at all times. The whole yaw output is therefore lifted out of it
(stick = w + dead band * sign(w)), which keeps ArduSub in its yaw-rate mode. Lingering at
the edge of that band made the heading jitter: inside it ArduSub switches to its heading hold.

Roll and pitch are left to ArduSub in both modes; the node sends neutral sticks unless
ArduSub is in the flight mode its own mode needs (read from mavros/state):

    mode   controls              depth                          ArduSub flight mode
    2d     surge, sway, yaw      held by ArduSub                ALT_HOLD
    3d     surge, sway, heave,   heave PID on the z stick       STABILIZE
           yaw

In 2d the heave part of the command goes to the z stick without feedback: in ALT_HOLD that
stick asks ArduSub for a climb rate, and ArduSub holds the depth when it is centred.
"""
from __future__ import annotations

import copy

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from mavros_msgs.msg import ManualControl, State
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from tf2_geometry_msgs import do_transform_vector3
from tf2_ros import Buffer, TransformException, TransformListener

from mr_pinchy_interface.utils import (
    vector3_stamped,
    vector3_to_array,
)


# ArduSub flight mode each controller mode needs, as mavros reports it in State.mode.
FLIGHT_MODE = {"2d": "ALT_HOLD", "3d": "STABILIZE"}
HEAVE = 2  # index in [surge, sway, heave, yaw]

# Dead bands as a fraction of full stick, from step_fit on the 2026-12-15 step tests, each kept
# a little under the fit. Thrusters: about 30 us of PWM around neutral (fitted 0.28 on surge,
# 0.32 on sway); a fixed width in PWM, so the fraction changes with ArduSub's pilot gain
# (JS_GAIN_DEFAULT, 0.25 during the step tests: full stick = 100 us). Refit after changing it.
# Yaw: dead zone of the r stick (fitted 0.12; ArduSub's RC4_DZ 40 us * pilot gain gives 0.10).
THRUSTER_DEAD_BAND = 0.25
YAW_DEAD_BAND = 0.11
# Feedforward stick over which the thruster offset fades in.
THRUSTER_BLEND = 0.1
# Largest rate of change of the command used in the feedforward, [m/s^2 x3, rad/s^2].
REF_RATE_LIMIT = np.array([0.1, 0.1, 0.1, 0.5])
IDENTIFIED_PILOT_GAIN = 0.25  # ArduSub pilot gain (JS_GAIN_DEFAULT) of the step tests behind the gains below


def dead_band_offset(ff, width: float, blend: float):
    """Stick offset that lifts the feedforward ff out of a dead band: width * sign(ff), fading in over |ff| < blend."""
    return width * np.clip(ff / blend, -1.0, 1.0)


def thruster_dead_band_offset(surge_ff: float, sway_ff: float, width: float = THRUSTER_DEAD_BAND,
                              blend: float = THRUSTER_BLEND) -> tuple[float, float]:
    """Surge and sway stick offsets for the feedforward, worked out per thruster pair."""
    pair_a = dead_band_offset(surge_ff + sway_ff, width, blend)
    pair_b = dead_band_offset(surge_ff - sway_ff, width, blend)
    return (pair_a + pair_b) / 2.0, (pair_a - pair_b) / 2.0


def normalize_tf_frame_id(frame_id: str) -> str:
    return str(frame_id).lstrip("/")


class LowLevelTwistController(Node):
    def __init__(self) -> None:
        super().__init__("low_level_twist_controller")

        self.declare_parameter("mode", "2d")
        self.declare_parameter("state_topic", "/mavros/state")

        self.declare_parameter("cmd_topic", "/mr_pinchy/cmd_vel")
        self.declare_parameter("odom_topic", "/mocap/mr_pinchy/odom_ekf")
        self.declare_parameter("manual_control_topic", "/mavros/manual_control/send")
        self.declare_parameter("base_link_frame", "mr_pinchy/base_link_ekf")
        # The tank box below is in the mocap frame; disable when odometry carries no pose.
        self.declare_parameter("enable_tank_check", True)
        # ArduSub turns a stick into thruster PWM as stick * pilot gain. The model and the gains are in
        # sticks at pilot gain 0.25. With a higher gain on the vehicle (more thrust, more speed) the same
        # PWM needs a smaller stick, so the output is scaled by 0.25 / pilot_gain and may reach
        # pilot_gain / 0.25 of the old full stick. Set it to the vehicle's JS_GAIN_DEFAULT.
        self.declare_parameter("pilot_gain", IDENTIFIED_PILOT_GAIN)

        cmd_topic = str(self.get_parameter("cmd_topic").value)
        odom_topic = str(self.get_parameter("odom_topic").value)
        mc_topic = str(self.get_parameter("manual_control_topic").value)
        state_topic = str(self.get_parameter("state_topic").value)
        self._mode = str(self.get_parameter("mode").value).lower()
        if self._mode not in FLIGHT_MODE:
            raise ValueError(f"mode must be one of {list(FLIGHT_MODE)}, got '{self._mode}'")
        self._base_link_frame = normalize_tf_frame_id(self.get_parameter("base_link_frame").value)
        self._enable_tank_check = bool(self.get_parameter("enable_tank_check").value)
        pilot_gain = float(self.get_parameter("pilot_gain").value)
        if not 0.1 <= pilot_gain <= 1.0:
            raise ValueError(f"pilot_gain must be within 0.1..1.0, got {pilot_gain}")
        self._stick_scale = IDENTIFIED_PILOT_GAIN / pilot_gain  # identified stick -> stick sent

        self._debug_log = False
        self._publish_rate_hz = 20.0
        self._odom_timeout_sec = 0.3
        self._tf_timeout = Duration(seconds=0.05)
        self._cmd_timeout_sec = 0.3

        # Gains for [surge, sway, heave, yaw], in stick fraction per m/s (rad/s for yaw).
        # Surge, sway and yaw come from step_fit on the 2026-12-15 step tests (pilot gain 0.25):
        # stick beyond the dead band -> velocity is first order with gain K = 0.34 m/s,
        # 0.27 m/s, 0.77 rad/s and time constant tau = 1.6, 1.3, 0.4 s, delay 0.35 s (0.3 s
        # fitted plus the sampling of this node).
        # Then kff = 1/K, and by the SIMC rule kp = tau / (K * 3 * delay), ki = kp / tau.
        # Heave acts in 3d only: there the z stick is thrust, so the integral carries the
        # buoyancy offset. Heave is hand-set, not yet fitted.
        self._tau = np.array([1.6, 1.3, 0.0, 0.4], dtype=float)
        self._kp = np.array([4.5, 4.5, 0.8, 0.6], dtype=float)
        self._ki = np.array([2.8, 3.5, 0.4, 1.4], dtype=float)
        self._kd = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
        self._integral = np.zeros(4, dtype=float)
        # largest stick fraction the integral may add, turned into a limit on the integral
        self._integral_limit = np.array([0.3, 0.3, 0.4, 0.3], dtype=float) / self._ki
        # Feedforward gain 1/K; the command's rate of change is estimated between commands
        self._kff = np.array([1.0 / 0.34, 1.0 / 0.27, 1.0 / 0.3, 1.0 / 0.77], dtype=float)
        self._ref_rate = np.zeros(4, dtype=float)
        self._prev_ref: np.ndarray | None = None
        self._prev_ref_sec: float = 0.0

        # Tank safety bounds: [[x_min, y_min, z_min], [x_max, y_max, z_max]]
        self._tank_range = np.array([[1.0, -1.8, 0.3], [6.0, 1.8, 3.0]])

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._mc_pub = self.create_publisher(ManualControl, mc_topic, qos)
        self.create_subscription(TwistStamped, cmd_topic, self._cmd_cb, 10)
        self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)
        self.create_subscription(State, state_topic, self._state_cb, 10)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._last_cmd: TwistStamped | None = None
        self._last_odom: Odometry | None = None
        self._flight_mode: str | None = None  # ArduSub's, from mavros/state
        self._last_odom_rx_sec: float = 0.0
        self._last_cmd_rx_sec: float = 0.0
        self._prev_meas: np.ndarray | None = None
        self._prev_feedback_sec: float | None = None
        self._last_ctrl_cmd = np.array([0.0, 0.0, 500.0, 0.0], dtype=float)
        self.create_timer(1.0 / self._publish_rate_hz, self._tick)
        self.get_logger().info(
            f"low_level_twist_controller: mode={self._mode} (needs {FLIGHT_MODE[self._mode]}), "
            f"cmd='{cmd_topic}', odom='{odom_topic}', state='{state_topic}', "
            f"manual_control='{mc_topic}', base_link_frd='{self._base_link_frame}', "
            f"rate={self._publish_rate_hz:.1f}Hz"
        )

    def _cmd_cb(self, msg: TwistStamped) -> None:
        self._last_cmd = msg
        self._last_cmd_rx_sec = self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        self._last_odom = msg
        self._last_odom_rx_sec = self.get_clock().now().nanoseconds * 1e-9

    def _state_cb(self, msg: State) -> None:
        self._flight_mode = msg.mode

    def _transform_vector_to_base_link(
        self,
        msg,
        *,
        source_frame: str,
        stamp=None,
    ) -> np.ndarray | None:
        source_frame = normalize_tf_frame_id(source_frame)
        if source_frame == self._base_link_frame:
            return vector3_to_array(msg)

        try:
            transform = self._tf_buffer.lookup_transform(
                self._base_link_frame,
                source_frame,
                rclpy.time.Time(),
                timeout=self._tf_timeout,
            )
        except TransformException as exc:
            self.get_logger().warn(
                f"TF {source_frame} -> {self._base_link_frame} unavailable: {exc}",
                throttle_duration_sec=2.0,
            )
            return None

        vector = vector3_stamped(msg, frame_id=source_frame, stamp=stamp)
        transformed = do_transform_vector3(vector, copy.deepcopy(transform))
        return vector3_to_array(transformed.vector)

    def _get_body_velocity(self, odom: Odometry) -> np.ndarray | None:
        source_frame = normalize_tf_frame_id(getattr(odom, "child_frame_id", ""))
        if not source_frame:
            return None
        stamp = getattr(getattr(odom, "header", None), "stamp", None)

        linear = self._transform_vector_to_base_link(
            odom.twist.twist.linear, source_frame=source_frame, stamp=stamp
        )
        angular = self._transform_vector_to_base_link(
            odom.twist.twist.angular, source_frame=source_frame, stamp=stamp
        )
        if linear is None or angular is None:
            return None
        return np.concatenate([linear, angular]).astype(float)

    def _get_position(self, odom: Odometry) -> np.ndarray:
        p = odom.pose.pose.position
        return np.array([p.x, p.y, p.z], dtype=float)

    def _command_in_base_link(self, msg: TwistStamped) -> np.ndarray | None:
        source_frame = normalize_tf_frame_id(msg.header.frame_id)
        linear = self._transform_vector_to_base_link(
            msg.twist.linear, source_frame=source_frame, stamp=msg.header.stamp
        )
        angular = self._transform_vector_to_base_link(
            msg.twist.angular, source_frame=source_frame, stamp=msg.header.stamp
        )
        if linear is None or angular is None:
            return None
        return np.concatenate([linear, angular]).astype(float)

    def _reset_pid(self) -> None:
        self._prev_meas = None
        self._prev_feedback_sec = None
        self._integral = np.zeros(4, dtype=float)
        self._prev_ref = None
        self._ref_rate = np.zeros(4, dtype=float)

    def _publish_manual_control(self, x: float, y: float, z: float, r: float) -> None:
        msg = ManualControl()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.x = float(x)
        msg.y = float(y)
        msg.z = float(z)
        msg.r = float(r)
        msg.buttons = 0
        self._mc_pub.publish(msg)

    def _publish_neutral(self) -> None:
        self._publish_manual_control(0.0, 0.0, 500.0, 0.0)
        self._last_ctrl_cmd = np.array([0.0, 0.0, 500.0, 0.0], dtype=float)

    def _tick(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9

        if self._last_cmd is None or (now - self._last_cmd_rx_sec) > self._cmd_timeout_sec:
            self._reset_pid()
            self._publish_neutral()
            if self._last_cmd is not None:
                self.get_logger().warn(
                    f"Command timeout ({self._cmd_timeout_sec:.2f}s); forcing zero control.",
                    throttle_duration_sec=2.0,
                )
            return

        if self._last_odom is None or (now - self._last_odom_rx_sec) > self._odom_timeout_sec:
            self._reset_pid()
            self._publish_neutral()
            if self._last_odom is not None:
                self.get_logger().warn(
                    f"Odometry timeout ({self._odom_timeout_sec:.2f}s); forcing zero control.",
                    throttle_duration_sec=2.0,
                )
            return

        # ArduSub has to be in the flight mode this controller mode is built for.
        if self._flight_mode != FLIGHT_MODE[self._mode]:
            self._reset_pid()
            self._publish_neutral()
            self.get_logger().warn(
                f"ArduSub flight mode is {self._flight_mode or 'unknown (no mavros state yet)'}; "
                f"{self._mode} mode needs {FLIGHT_MODE[self._mode]}. Forcing zero control.",
                throttle_duration_sec=2.0,
            )
            return

        # Tank range safety check
        pos = self._get_position(self._last_odom)
        if self._enable_tank_check and (
            np.any(pos < self._tank_range[0]) or np.any(pos > self._tank_range[1])
        ):
            self._reset_pid()
            self._publish_neutral()
            self.get_logger().warn(
                "Out of tank range; forcing zero control.",
                throttle_duration_sec=1.0,
            )
            return

        nu_cmd = self._command_in_base_link(self._last_cmd)
        if nu_cmd is None:
            self._reset_pid()
            self._publish_neutral()
            return

        nu = self._get_body_velocity(self._last_odom)
        if nu is None:
            self._reset_pid()
            self._publish_neutral()
            return

        # Velocity error on [surge, sway, heave, yaw]
        ref = np.array([nu_cmd[0], nu_cmd[1], nu_cmd[2], nu_cmd[5]], dtype=float)
        meas = np.array([nu[0], nu[1], nu[2], nu[5]], dtype=float)
        error = ref - meas

        # Rate of change of the command, between two received commands, limited and smoothed
        if self._prev_ref is None:
            self._prev_ref, self._prev_ref_sec = ref, self._last_cmd_rx_sec
        elif self._last_cmd_rx_sec > self._prev_ref_sec + 1e-3:
            rate = (ref - self._prev_ref) / (self._last_cmd_rx_sec - self._prev_ref_sec)
            self._ref_rate += 0.3 * (np.clip(rate, -REF_RATE_LIMIT, REF_RATE_LIMIT) - self._ref_rate)
            self._prev_ref, self._prev_ref_sec = ref, self._last_cmd_rx_sec

        # Derivative on measurement (avoids derivative kick on reference changes)
        if self._prev_meas is not None and self._prev_feedback_sec is not None:
            dt = now - self._prev_feedback_sec
            if dt > 1e-6:
                deriv = -(meas - self._prev_meas) / dt
                self._integral += error * dt
                self._integral = np.clip(
                    self._integral, -self._integral_limit, self._integral_limit
                )
            else:
                deriv = np.zeros(4, dtype=float)
        else:
            deriv = np.zeros(4, dtype=float)

        self._prev_meas = meas.copy()
        self._prev_feedback_sec = now

        feedforward = self._kff * (ref + self._tau * self._ref_rate)
        output = (
            feedforward
            + self._kp * error
            + self._ki * self._integral
            + self._kd * deriv
        )
        if self._mode == "2d":  # depth belongs to ArduSub: the z stick only asks it for a climb rate
            output[HEAVE] = self._kff[HEAVE] * ref[HEAVE]
            self._integral[HEAVE] = 0.0
        surge_offset, sway_offset = thruster_dead_band_offset(feedforward[0], feedforward[1])
        output[0] += surge_offset
        output[1] += sway_offset
        output = self._stick_scale * np.clip(output, -1.0 / self._stick_scale, 1.0 / self._stick_scale)
        output_limit = 1000.0
        # FRD body frame -> ArduSub ManualControl:
        #   surge (+x = forward)  -> MC.x (+1000 = forward)   same sign
        #   sway  (+y = right)    -> MC.y (+1000 = right)     same sign
        #   heave (+z = down)     -> MC.z (>500 = ascend)     inverted
        #   yaw   (+rz = CW)     -> MC.r (+1000 = CW)        same sign
        x = float(output[0]) * output_limit
        y = float(output[1]) * output_limit
        z = float(-output[2]) * output_limit/2 + 500.0
        r = float(output[3]) * output_limit
        alpha = np.array([0.7, 0.7, 0.7, 0.7], dtype=float)
        self._last_ctrl_cmd = alpha * np.array([x, y, z, r]) + (1 - alpha) * self._last_ctrl_cmd
        
        if self._debug_log:
            self.get_logger().info(
                f"err=({error[0]:.3f},{error[1]:.3f},{error[2]:.3f},{error[3]:.3f}) "
                f"mc=(x={x:.0f},y={y:.0f},z={z:.0f},r={r:.0f})"
            )

        # Yaw leaves its dead band after the smoothing, so that a sign change jumps across the band.
        yaw_jump = output_limit * YAW_DEAD_BAND * self._stick_scale
        r_stick = self._last_ctrl_cmd[3] + yaw_jump * np.sign(self._last_ctrl_cmd[3])
        self._publish_manual_control(
            self._last_ctrl_cmd[0], self._last_ctrl_cmd[1], self._last_ctrl_cmd[2], float(np.clip(r_stick, -output_limit, output_limit))
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LowLevelTwistController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
