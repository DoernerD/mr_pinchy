#!/usr/bin/env python3
"""
joy_bridge_mac.py -- read a gamepad on the macOS host and stream it to the
`joy_udp_bridge` ROS node running in the Linux VM.

Why: OrbStack cannot pass a USB or Bluetooth gamepad through to the VM, so the
VM's joy_node never sees it. This script runs on the Mac instead, reads the
controller through SDL's GameController API (standardised Xbox-style names,
whatever the physical pad), and sends the state as JSON over UDP. All mapping
to the sensor_msgs/Joy layout happens on the ROS side, in joy_udp_bridge.py.

Setup (once, on the Mac):
    python3 -m venv ~/.venvs/pinchy-joy
    ~/.venvs/pinchy-joy/bin/pip install pygame

Run (on the Mac, while the sim bringup runs in the VM):
    ~/.venvs/pinchy-joy/bin/python joy_bridge_mac.py [--host smarcubuntu22.orb.local] [--port 9876]

Packets go out at --rate Hz even when nothing changes, so the VM side can
treat silence as "controller gone" and release the deadman.
"""
import argparse
import json
import os
import signal
import socket
import sys
import time

# Must be set before pygame/SDL initialise: the script has no window, so it is
# always a "background" app as far as SDL is concerned.
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
# SDL otherwise swallows SIGINT and turns it into a QUIT event, so Ctrl-C
# would do nothing. Keep Python's handler (KeyboardInterrupt).
os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")

import pygame  # noqa: E402
from pygame._sdl2 import controller  # noqa: E402

AXES = {
    "lx": pygame.CONTROLLER_AXIS_LEFTX,
    "ly": pygame.CONTROLLER_AXIS_LEFTY,
    "rx": pygame.CONTROLLER_AXIS_RIGHTX,
    "ry": pygame.CONTROLLER_AXIS_RIGHTY,
    "lt": pygame.CONTROLLER_AXIS_TRIGGERLEFT,
    "rt": pygame.CONTROLLER_AXIS_TRIGGERRIGHT,
}
BUTTONS = {
    "a": pygame.CONTROLLER_BUTTON_A,
    "b": pygame.CONTROLLER_BUTTON_B,
    "x": pygame.CONTROLLER_BUTTON_X,
    "y": pygame.CONTROLLER_BUTTON_Y,
    "back": pygame.CONTROLLER_BUTTON_BACK,
    "guide": pygame.CONTROLLER_BUTTON_GUIDE,
    "start": pygame.CONTROLLER_BUTTON_START,
    "ls": pygame.CONTROLLER_BUTTON_LEFTSTICK,
    "rs": pygame.CONTROLLER_BUTTON_RIGHTSTICK,
    "lb": pygame.CONTROLLER_BUTTON_LEFTSHOULDER,
    "rb": pygame.CONTROLLER_BUTTON_RIGHTSHOULDER,
    "up": pygame.CONTROLLER_BUTTON_DPAD_UP,
    "down": pygame.CONTROLLER_BUTTON_DPAD_DOWN,
    "left": pygame.CONTROLLER_BUTTON_DPAD_LEFT,
    "right": pygame.CONTROLLER_BUTTON_DPAD_RIGHT,
}


def open_first_controller():
    for i in range(pygame.joystick.get_count()):
        if controller.is_controller(i):
            return controller.Controller(i)
    return None


def read_state(pad):
    # SDL convention: sticks -32768..32767 with RIGHT and DOWN positive,
    # triggers 0..32767. Sent as-is (normalised); joy_udp_bridge converts.
    axes = {k: max(-1.0, pad.get_axis(a) / 32767.0) for k, a in AXES.items()}
    buttons = {k: int(pad.get_button(b)) for k, b in BUTTONS.items()}
    return axes, buttons


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="smarcubuntu22.orb.local",
                    help="VM hostname or IP running joy_udp_bridge")
    ap.add_argument("--port", type=int, default=9876)
    ap.add_argument("--rate", type=float, default=50.0, help="send rate in Hz")
    ap.add_argument("--verbose", action="store_true", help="print the state when it changes")
    args = ap.parse_args()

    # Stop cleanly on Ctrl-C and on kill, even if started from a shell that
    # left SIGINT ignored (background jobs of non-interactive shells do).
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    addr = (socket.gethostbyname(args.host), args.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    pygame.init()
    controller.init()

    pad = None
    seq = 0
    last_print = None
    period = 1.0 / args.rate
    print(f"joy_bridge_mac: sending to {addr[0]}:{addr[1]} at {args.rate:.0f} Hz. Ctrl-C to stop.")
    try:
        while True:
            t0 = time.monotonic()
            # Device hot-plug arrives as events; SDL only enumerates pads once
            # the event loop has run, so (re)open on every add/remove.
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return 0
                if e.type in (pygame.CONTROLLERDEVICEADDED, pygame.CONTROLLERDEVICEREMOVED):
                    pad = open_first_controller()
                    print(f"joy_bridge_mac: controller {'connected' if pad else 'lost'}")

            if pad is not None and pad.attached():
                axes, buttons = read_state(pad)
                seq += 1
                sock.sendto(json.dumps({"seq": seq, "axes": axes, "buttons": buttons}).encode(), addr)
                if args.verbose:
                    snap = ({k: round(v, 2) for k, v in axes.items()},
                            [k for k, v in buttons.items() if v])
                    if snap != last_print:
                        print(snap)
                        last_print = snap
            # No controller: send nothing, and the VM side times out to neutral.

            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
