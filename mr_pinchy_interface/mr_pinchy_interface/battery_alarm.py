#!/usr/bin/env python3
"""
battery_alarm.py -- make noise when the ROV's battery voltage drops below a
threshold (default 13.0 V).

Two ways to run it:

  * With the bringup (normal case): bluerov2_real_bringup.launch.py and
    brov_bringup.launch.py start `battery_alarm_node`, which listens to
    mavros' /mavros/battery. No address or system ID needed: mavros already
    talks to the vehicle chosen with tgt_system.
        ros2 launch ... battery_alarm_threshold:=13.5   # other threshold
        ros2 launch ... battery_alarm:=false            # leave it out

  * Standalone, without ROS (any laptop with Python 3.8+, standard library
    only): this file reads SYS_STATUS from BlueOS's mavlink2rest over HTTP.
    It only reads what BlueOS already has and changes nothing on the vehicle.
        python3 battery_alarm.py                        # bubble (192.168.32.210)
        python3 battery_alarm.py --host 192.168.32.110  # another BlueOS ROV
        python3 battery_alarm.py --test-sound           # check the speakers

Alarm logic (same in both):
  * LOW: voltage stays below the threshold for `hold` seconds (thrust bursts
    sag the voltage for a moment; those should not trigger). A siren plus the
    spoken voltage, NONSTOP (`repeat` 0) until the voltage is back above
    threshold + hysteresis, or the alarm is stopped. Deliberately annoying.
  * NO DATA: no fresh voltage for `stale` seconds. A two-tone klaxon every
    `stale_repeat` seconds, so a lost link never looks like a healthy battery.

Sound: the tones are generated here, then played with
    macOS: afplay              Windows: winsound (built in)
    OrbStack VM: afplay on the Mac, through OrbStack's `mac` command
    Linux: paplay, pw-play, aplay or ffplay, whichever is installed
           (Ubuntu: sudo apt install pulseaudio-utils  or  alsa-utils)
Voice (optional): say (macOS / OrbStack), spd-say / espeak-ng / espeak
    (Linux), System.Speech through PowerShell (Windows).
With no player at all it falls back to the terminal bell and says so at start.
"""
import argparse
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave

IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"
# Inside an OrbStack Linux machine: no audio device, but `mac <cmd>` runs
# <cmd> on the Mac host (and translates paths under $HOME).
IS_ORBSTACK = (not IS_MAC and not IS_WIN and os.path.isdir("/opt/orbstack-guest")
               and shutil.which("mac") is not None)


# --------------------------------------------------------------------------
# Sound
# --------------------------------------------------------------------------

def write_tone(path, segments, rate=22050, volume=0.95):
    """Write a mono 16-bit WAV of (f_start_Hz, f_end_Hz, seconds) segments.

    f = 0 is silence. The wave is an overdriven sine, nearly square: much
    louder and harsher than a sine at the same level, which is the point.
    """
    frames = bytearray()
    phase = 0.0
    drive = 5.0
    norm = math.tanh(drive)
    for f0, f1, dur in segments:
        n = int(rate * dur)
        fade = min(int(rate * 0.004), n // 2)  # 4 ms ramps, no clicks
        for i in range(n):
            amp = 0.0
            if f0 > 0:
                phase += 2 * math.pi * (f0 + (f1 - f0) * i / n) / rate
                env = min(1.0, i / fade, (n - i) / fade) if fade else 1.0
                amp = volume * env * math.tanh(drive * math.sin(phase)) / norm
            frames += struct.pack("<h", int(amp * 32767))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


# LOW: siren sweeping 600 -> 1500 -> 600 Hz, 4 s.
SIREN = [(600, 1500, 0.5), (1500, 600, 0.5)] * 4
# NO DATA: two-tone klaxon 950 / 650 Hz, 4 s.
KLAXON = [(950, 950, 0.4), (650, 650, 0.4)] * 5


def find_player():
    """Return a command prefix that plays a WAV file, 'winsound', or None."""
    if IS_WIN:
        return "winsound"
    if IS_MAC and shutil.which("afplay"):
        return ["afplay"]
    if IS_ORBSTACK:
        return ["mac", "afplay"]
    for cmd in (["paplay"], ["pw-play"], ["aplay", "-q"],
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


def find_voice():
    """Return a function phrase -> command list, or None."""
    if IS_MAC and shutil.which("say"):
        return lambda s: ["say", s]
    if IS_ORBSTACK:
        return lambda s: ["mac", "say", s]
    if IS_WIN:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if ps:
            return lambda s: [ps, "-NoProfile", "-Command",
                              "Add-Type -AssemblyName System.Speech; "
                              "(New-Object System.Speech.Synthesis."
                              "SpeechSynthesizer).Speak('%s')" % s.replace("'", "")]
        return None
    if shutil.which("spd-say"):
        return lambda s: ["spd-say", "-w", s]
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            return lambda s, exe=exe: [exe, s]
    return None


class Noise:
    """Plays an alarm in a background thread, never two at a time."""

    def __init__(self, speak=True):
        tmp_parent = None
        if IS_ORBSTACK:
            # The Mac sees the VM's $HOME but not its /tmp.
            tmp_parent = os.path.expanduser("~/.cache")
            os.makedirs(tmp_parent, exist_ok=True)
        self.tmpdir = tempfile.mkdtemp(prefix="battery_alarm_", dir=tmp_parent)
        self.sounds = {
            "low": os.path.join(self.tmpdir, "low.wav"),
            "stale": os.path.join(self.tmpdir, "stale.wav"),
        }
        write_tone(self.sounds["low"], SIREN)
        write_tone(self.sounds["stale"], KLAXON)
        self.proc = None
        self.closed = False
        self.player = find_player()
        self.voice = find_voice() if speak else None
        self.busy = threading.Lock()

    def describe(self):
        if self.player == "winsound":
            snd = "winsound"
        elif self.player:
            snd = " ".join(self.player)
        else:
            snd = ("NONE FOUND, using the terminal bell (Linux: install "
                   "pulseaudio-utils or alsa-utils)")
        voice = " ".join(self.voice("")[:-1]) if self.voice else "off/none"
        return "sound: %s, voice: %s" % (snd, voice)

    def _cmd(self, cmd, timeout):
        if self.closed:
            return
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        finally:
            self.proc = None

    def _play_file(self, path):
        if self.player == "winsound":
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME)
        elif self.player:
            self._cmd(self.player + [path], timeout=10)
        else:
            sys.stdout.write("\a")
            sys.stdout.flush()

    def _run(self, kind, phrase):
        try:
            self._play_file(self.sounds[kind])
            if self.voice and phrase:
                self._cmd(self.voice(phrase), timeout=15)
        except Exception as e:  # a broken player must not stop the watching
            sys.stderr.write("\a[battery_alarm: sound failed: %s]\n" % e)
        finally:
            self.busy.release()

    def play(self, kind, phrase="", wait=False):
        if not self.busy.acquire(blocking=wait):
            return  # previous alarm still playing
        t = threading.Thread(target=self._run, args=(kind, phrase), daemon=True)
        t.start()
        if wait:
            t.join()

    def close(self):
        self.closed = True
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()  # don't leave a siren running after we exit
        shutil.rmtree(self.tmpdir, ignore_errors=True)


# --------------------------------------------------------------------------
# Alarm logic, independent of where the voltage comes from
# --------------------------------------------------------------------------

class BatteryAlarm:
    """Feed voltages with update(), call tick() about once a second.

    tick() plays sounds when needed and returns (state, text), with state
    one of 'waiting', 'ok', 'below', 'low', 'stale', 'unknown'.
    """

    def __init__(self, noise, threshold=13.0, hysteresis=0.2, hold=3.0,
                 repeat=0.0, stale=10.0, stale_repeat=10.0):
        self.noise = noise
        self.threshold = threshold
        self.hysteresis = hysteresis
        self.hold = hold
        self.repeat = repeat  # 0 = nonstop
        self.stale_repeat = stale_repeat
        self.stale = stale
        self.volts = None
        self.have_data = False
        self.last_fresh = time.monotonic()  # grace period at start-up
        self.below_since = None
        self.alarm_on = False
        self.last_alarm = 0.0

    def describe(self):
        return ("alarm below %.2f V (held %.0f s, %s), clears above %.2f V, "
                "NO DATA after %.0f s"
                % (self.threshold, self.hold,
                   "nonstop" if self.repeat <= 0 else "every %.0f s" % self.repeat,
                   self.threshold + self.hysteresis, self.stale))

    def update(self, volts, now=None):
        """A fresh reading; None (or NaN) if the autopilot reports no voltage."""
        if volts is not None and (math.isnan(volts) or volts >= 65.0):
            volts = None  # SYS_STATUS 65535 mV = unknown
        self.volts = volts
        self.have_data = True
        self.last_fresh = time.monotonic() if now is None else now

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        if now - self.last_fresh > self.stale:
            self.below_since = None
            if now - self.last_alarm > self.stale_repeat:
                self.noise.play("stale", "No battery data")
                self.last_alarm = now
            return "stale", "NO DATA for %.0f s" % (now - self.last_fresh)
        if not self.have_data:
            return "waiting", "waiting for data"
        if self.volts is None:
            return "unknown", "voltage unknown (autopilot reports none)"

        v = self.volts
        if v < self.threshold:
            if self.below_since is None:
                self.below_since = now
            if now - self.below_since >= self.hold:
                self.alarm_on = True
        else:
            self.below_since = None
            if v > self.threshold + self.hysteresis:
                self.alarm_on = False

        if self.alarm_on:
            if now - self.last_alarm >= self.repeat:
                self.noise.play("low", "Battery low, %.1f volts" % v)
                self.last_alarm = now
            return "low", "%.2f V  LOW BATTERY" % v
        if self.below_since is not None:
            return "below", "%.2f V  below threshold..." % v
        return "ok", "%.2f V  ok" % v


# --------------------------------------------------------------------------
# Standalone: BlueOS / mavlink2rest over HTTP
# --------------------------------------------------------------------------

def get_json(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def find_sysid(base, timeout):
    """System ID whose autopilot (component 1) sends SYS_STATUS."""
    vehicles = get_json(base + "/vehicles", timeout)
    ids = [int(k) for k, v in vehicles.items()
           if "SYS_STATUS" in v.get("components", {}).get("1", {}).get("messages", {})]
    if not ids:
        raise ValueError("no autopilot with SYS_STATUS on this BlueOS")
    if len(ids) > 1:
        print("\nSeveral autopilots seen (%s), using %d; pass --sysid to choose."
              % (ids, min(ids)))
    return min(ids)


def watch_blueos(args, alarm):
    base = "http://%s/mavlink2rest/mavlink" % args.host
    timeout = 3.0
    sysid = args.sysid
    url = None
    last_counter = None
    tty = sys.stdout.isatty()
    last_state = None

    while True:
        now = time.monotonic()
        err = None
        try:
            if url is None:
                if sysid is None:
                    sysid = find_sysid(base, timeout)
                url = "%s/vehicles/%d/components/1/messages/SYS_STATUS" % (base, sysid)
                print("\nWatching %s" % url)
            data = get_json(url, timeout)
            counter = data["status"]["time"]["counter"]
            if counter != last_counter:  # BlueOS keeps the last message forever
                last_counter = counter
                mv = data["message"]["voltage_battery"]
                alarm.update(mv / 1000.0, now)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            err = str(getattr(e, "reason", e))

        state, text = alarm.tick(now)
        if err and state in ("stale", "waiting"):
            text += " (%s)" % err
        if tty:
            print("\r%s  %-60s" % (time.strftime("%H:%M:%S"), text[:60]),
                  end="", flush=True)
        elif state != last_state:
            print("%s  %s" % (time.strftime("%H:%M:%S"), text), flush=True)
        last_state = state
        time.sleep(max(0.0, args.period - (time.monotonic() - now)))


def main():
    p = argparse.ArgumentParser(
        description="Alarm when a BlueOS ROV's battery voltage drops too low "
                    "(standalone; the ROS bringup uses battery_alarm_node).")
    p.add_argument("--host", default="192.168.32.210",
                   help="BlueOS address (default: bubble, 192.168.32.210)")
    p.add_argument("--sysid", type=int, default=None,
                   help="vehicle MAVLink system ID (default: found automatically)")
    p.add_argument("--threshold", type=float, default=13.0,
                   help="alarm below this voltage [V] (default 13.0)")
    p.add_argument("--hysteresis", type=float, default=0.2,
                   help="alarm clears above threshold + this [V] (default 0.2)")
    p.add_argument("--hold", type=float, default=3.0,
                   help="seconds below threshold before alarming (default 3)")
    p.add_argument("--repeat", type=float, default=0.0,
                   help="seconds between low-battery alarms (default 0 = nonstop)")
    p.add_argument("--stale-repeat", type=float, default=10.0,
                   help="seconds between NO DATA alarms (default 10)")
    p.add_argument("--stale", type=float, default=10.0,
                   help="seconds without fresh data before NO DATA (default 10)")
    p.add_argument("--period", type=float, default=1.0,
                   help="poll period [s] (default 1)")
    p.add_argument("--no-voice", action="store_true",
                   help="tones only, no spoken message")
    p.add_argument("--test-sound", action="store_true",
                   help="play both alarms once and exit")
    args = p.parse_args()
    # kill/SIGTERM: exit through the finally below, which removes the temp files
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    noise = Noise(speak=not args.no_voice)
    try:
        print(noise.describe())
        if args.test_sound:
            noise.play("low", "Battery low, test", wait=True)
            noise.play("stale", "No battery data, test", wait=True)
            return
        alarm = BatteryAlarm(noise, args.threshold, args.hysteresis,
                             args.hold, args.repeat, args.stale,
                             args.stale_repeat)
        print(alarm.describe() + ". Ctrl-C to stop.")
        watch_blueos(args, alarm)
    finally:
        noise.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
