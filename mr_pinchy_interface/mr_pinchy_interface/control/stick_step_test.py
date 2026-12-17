#!/usr/bin/env python3
"""Open-loop stick steps for identifying the stick -> velocity response (no feedback).

    joy --> stick_step_test --> mavros/manual_control/send

Press LB to start the sequence. One axis at a time (surge, sway, yaw), and for each amplitude
a doublet: +A for on_sec, neutral for off_sec, -A for on_sec, neutral for off_sec, so the
robot ends roughly where it started. Amplitudes are fractions of full stick.

Pressing LB again or moving a stick pauses the sequence. While it is paused (or not started)
the joystick sticks drive the robot directly (MANUAL_GAIN of full stick at full deflection),
also without feedback, e.g. to move away from a wall. LB then resumes at the start of the
step that was interrupted. After the last step LB starts the sequence from the beginning.

The sequence only runs in the given ArduSub flight mode (ALT_HOLD by default: ArduSub
holds the depth and levels roll and pitch) and pauses when the mode changes or the joystick
goes silent. This node takes the place of low_level_twist_controller, which publishes on
the same topic. Record with record_bag_dvl and fit with step_fit.
"""
from __future__ import annotations

import numpy as np
import rclpy
from mavros_msgs.msg import ManualControl, State
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy

RATE_HZ = 20.0
JOY_TIMEOUT = 0.5      # s
MANUAL_GAIN = 0.5      # stick fraction at full joystick deflection while driving by hand
STICK_DEADZONE = 0.1   # joystick deflections below this count as centred
# Joystick: left stick = surge / sway, right stick = heave / yaw (as in trajectory_tracker).
SURGE_AXIS, SWAY_AXIS, HEAVE_AXIS, YAW_AXIS = 1, 0, 4, 3
AXES = {"surge": 0, "sway": 1, "yaw": 2}  # index in the stick vector [x, y, r]


def step_sequence(axes, amplitudes, on_sec: float, off_sec: float) -> list[tuple[float, np.ndarray]]:
    """The sequence as (end time, stick [x, y, r] in fractions of full stick), in order."""
    steps, t = [], 0.0
    for axis in axes:
        for amplitude in amplitudes:
            for value, duration in ((amplitude, on_sec), (0.0, off_sec), (-amplitude, on_sec), (0.0, off_sec)):
                stick = np.zeros(3)
                stick[AXES[axis]] = value
                t += duration
                steps.append((t, stick))
    return steps


def stick_at(steps, t: float) -> np.ndarray | None:
    """Stick of the sequence at time t; None once the sequence is over."""
    for end, stick in steps:
        if t < end:
            return stick
    return None


def step_start(steps, t: float) -> tuple[int, float]:
    """Number (from 1) and start time of the step that is active at time t."""
    done = [end for end, _ in steps if end <= t]
    return min(len(done) + 1, len(steps)), (done[-1] if done else 0.0)


class StickStepTest(Node):
    def __init__(self) -> None:
        super().__init__("stick_step_test")

        self.declare_parameter("joy_topic", "joy")
        self.declare_parameter("state_topic", "mavros/state")
        self.declare_parameter("manual_control_topic", "mavros/manual_control/send")
        self.declare_parameter("start_button", 4)             # LB: press to start, pause or resume
        self.declare_parameter("flight_mode", "ALT_HOLD")     # ArduSub mode the sequence needs
        self.declare_parameter("axes", "surge,sway,yaw")
        self.declare_parameter("amplitudes", "0.1,0.2,0.4,0.6,0.8")
        self.declare_parameter("on_sec", 5.0)
        self.declare_parameter("off_sec", 3.0)

        def param(name: str):
            return self.get_parameter(name).value

        self._start_button = int(param("start_button"))
        self._required_mode = str(param("flight_mode"))
        axes = [name.strip() for name in str(param("axes")).split(",")]
        amplitudes = [float(a) for a in str(param("amplitudes")).split(",")]
        if any(name not in AXES for name in axes) or any(not 0.0 < a <= 1.0 for a in amplitudes):
            raise ValueError(f"axes are from {list(AXES)}, amplitudes in (0, 1]; got {axes}, {amplitudes}")
        self._steps = step_sequence(axes, amplitudes, float(param("on_sec")), float(param("off_sec")))

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._stick_pub = self.create_publisher(ManualControl, str(param("manual_control_topic")), qos)
        self.create_subscription(Joy, str(param("joy_topic")), self._joy_cb, 10)
        self.create_subscription(State, str(param("state_topic")), self._state_cb, 10)

        self._joy: Joy | None = None
        self._last_joy_sec = 0.0
        self._flight_mode: str | None = None
        self._was_pressed = True  # a button already down at startup does not count as a press
        self._running = False
        self._t0 = 0.0            # time at which the sequence would have started
        self._resume_at = 0.0     # sequence time to continue from at the next LB press
        self._last_stick = np.zeros(3)
        self.create_timer(1.0 / RATE_HZ, self._tick)
        self.get_logger().info(
            f"stick_step_test: axes {axes}, amplitudes {amplitudes}, {self._steps[-1][0]:.0f} s in total, "
            f"needs {self._required_mode}; press button {self._start_button} to start, pause or resume"
        )

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _state_cb(self, msg: State) -> None:
        self._flight_mode = msg.mode

    def _joy_cb(self, msg: Joy) -> None:
        self._joy = msg
        self._last_joy_sec = self._now()
        pressed = len(msg.buttons) > self._start_button and msg.buttons[self._start_button] == 1
        if pressed and not self._was_pressed:
            if self._running:
                self._pause("button pressed")
            elif self._flight_mode != self._required_mode:
                self.get_logger().warn(
                    f"ArduSub flight mode is {self._flight_mode or 'unknown'}, need {self._required_mode}; not starting.")
            else:
                self._running, self._t0 = True, self._now() - self._resume_at
                number = step_start(self._steps, self._resume_at)[0]
                self.get_logger().info(f"Step sequence running from step {number} of {len(self._steps)}.")
        self._was_pressed = pressed
        stick, z = self._manual_stick()
        if self._running and (np.any(stick) or z != 0.5):
            self._pause("stick moved, joystick takes over")

    def _manual_stick(self) -> tuple[np.ndarray, float]:
        """Sticks [x, y, r] and z asked for by the joystick (fractions of full stick; z in 0..1, 0.5 neutral)."""
        if self._joy is None or self._now() - self._last_joy_sec > JOY_TIMEOUT \
                or len(self._joy.axes) <= max(SURGE_AXIS, SWAY_AXIS, HEAVE_AXIS, YAW_AXIS):
            return np.zeros(3), 0.5
        axes = np.array(self._joy.axes, dtype=float)
        axes[np.abs(axes) < STICK_DEADZONE] = 0.0
        # Joystick up and left are positive; the ArduSub sticks are forward, right, clockwise, up.
        stick = MANUAL_GAIN * np.array([axes[SURGE_AXIS], -axes[SWAY_AXIS], -axes[YAW_AXIS]])
        return stick, 0.5 + 0.5 * MANUAL_GAIN * axes[HEAVE_AXIS]

    def _pause(self, reason: str) -> None:
        number, self._resume_at = step_start(self._steps, self._now() - self._t0)
        self._running = False
        self.get_logger().info(
            f"Step sequence paused in step {number} of {len(self._steps)}: {reason}. LB repeats this step and goes on.")

    def _tick(self) -> None:
        stick, z = self._manual_stick()
        if self._running:
            sequence_stick = stick_at(self._steps, self._now() - self._t0)
            if self._now() - self._last_joy_sec > JOY_TIMEOUT:
                self._pause("joystick timeout")
            elif self._flight_mode != self._required_mode:
                self._pause(f"flight mode changed to {self._flight_mode}")
            elif sequence_stick is None:
                self._running, self._resume_at = False, 0.0
                self.get_logger().info("Step sequence finished. LB starts it from the beginning.")
            else:
                stick, z = sequence_stick, 0.5
                if not np.array_equal(stick, self._last_stick):
                    self.get_logger().info(f"sticks x={stick[0]:+.2f}, y={stick[1]:+.2f}, r={stick[2]:+.2f}")
        self._last_stick = stick

        msg = ManualControl()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.x, msg.y, msg.r = (1000.0 * float(s) for s in stick)
        msg.z = 1000.0 * float(z)
        msg.buttons = 0
        self._stick_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StickStepTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
