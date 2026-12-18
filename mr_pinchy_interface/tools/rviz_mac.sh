#!/usr/bin/env bash
# Start the tank RViz (launch/bubble_tank_rviz.launch.py) on the Mac, against the ROS stack in the VM.
#
# Uses the RoboStack env in ~/robostack (pixi, ROS 2 Humble, Fast DDS with unicast peers to the VM:
# ~/robostack/fastdds_orb.xml; the VM's side is ~/dev/fastdds_orb.xml there). mr_pinchy_interface is not
# built on the Mac: it is registered in a small ament index overlay pointing at this source tree, so that
# package:// mesh paths resolve. Extra arguments go to the launch file, e.g.
#   tools/rviz_mac.sh publish_tank_tf:=false
#   ROS_DOMAIN_ID=42 tools/rviz_mac.sh        # another domain, e.g. for a bag replay
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROBOSTACK="${ROBOSTACK:-$HOME/robostack}"
OVERLAY="$ROBOSTACK/.viz_overlay"

mkdir -p "$OVERLAY/share/ament_index/resource_index/packages"
touch "$OVERLAY/share/ament_index/resource_index/packages/mr_pinchy_interface"
ln -sfn "$PKG_DIR" "$OVERLAY/share/mr_pinchy_interface"

cd "$ROBOSTACK"
exec pixi run -e humble bash -c '
  export AMENT_PREFIX_PATH="$0:$AMENT_PREFIX_PATH"
  exec ros2 launch "$1/launch/bubble_tank_rviz.launch.py" "${@:2}"
' "$OVERLAY" "$PKG_DIR" "$@"
