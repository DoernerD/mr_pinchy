#!/usr/bin/env python3
"""
battery_alarm_node -- battery alarm on mavros' battery topic.

Started by bluerov2_real_bringup.launch.py and brov_bringup.launch.py. Listens
to sensor_msgs/BatteryState on `battery_topic` (default /mavros/battery, which
mavros fills from the vehicle's SYS_STATUS) and makes noise when the voltage
stays below `threshold`, or when no message arrives for `stale` seconds.
The alarm logic and the sounds live in battery_alarm.py; see there.

Parameters: battery_topic, threshold [V], hysteresis [V], hold [s],
repeat [s] (0 = nonstop), stale [s], stale_repeat [s], voice (bool).
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState

from mr_pinchy_interface.battery_alarm import BatteryAlarm, Noise


class BatteryAlarmNode(Node):
    def __init__(self):
        super().__init__("battery_alarm")
        topic = self.declare_parameter("battery_topic", "/mavros/battery").value
        threshold = self.declare_parameter("threshold", 13.0).value
        hysteresis = self.declare_parameter("hysteresis", 0.2).value
        hold = self.declare_parameter("hold", 3.0).value
        repeat = self.declare_parameter("repeat", 0.0).value
        stale = self.declare_parameter("stale", 10.0).value
        stale_repeat = self.declare_parameter("stale_repeat", 10.0).value
        voice = self.declare_parameter("voice", True).value

        self.noise = Noise(speak=voice)
        self.alarm = BatteryAlarm(self.noise, threshold, hysteresis, hold,
                                  repeat, stale, stale_repeat)
        self.last_state = None
        self.last_log = 0.0

        # mavros publishes BEST_EFFORT; sensor-data QoS matches it.
        self.create_subscription(BatteryState, topic, self.on_battery,
                                 qos_profile_sensor_data)
        self.create_timer(1.0, self.on_timer)
        self.get_logger().info("Listening to %s: %s; %s"
                               % (topic, self.alarm.describe(),
                                  self.noise.describe()))

    def on_battery(self, msg):
        self.alarm.update(msg.voltage)

    def on_timer(self):
        state, text = self.alarm.tick()
        now = self.get_clock().now().nanoseconds * 1e-9
        changed = state != self.last_state
        # Log on every change, and every 60 s while something is wrong.
        if changed or (state in ("low", "stale") and now - self.last_log > 60.0):
            log = self.get_logger()
            if state in ("low", "stale"):
                log.error("Battery: " + text)
            elif state in ("below", "unknown", "waiting"):
                log.warn("Battery: " + text)
            else:
                log.info("Battery: " + text)
            self.last_log = now
        self.last_state = state

    def destroy_node(self):
        self.noise.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BatteryAlarmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
