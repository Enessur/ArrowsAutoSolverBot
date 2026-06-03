import os
import subprocess
import time

import cv2
import numpy as np


class Controller:
    def __init__(self, config):
        self.adb_path = config.get("adb_path", "adb")
        self.adb_serial = config.get("adb_serial", "")
        self.tap_delay = config.get("tap_delay", 0.15)
        self.screenshot_path = config.get("screenshot_path", "debug/latest_screen.png")
        out_dir = os.path.dirname(self.screenshot_path) or "."
        os.makedirs(out_dir, exist_ok=True)

    def _adb_base(self):
        cmd = [self.adb_path]
        if self.adb_serial:
            cmd.extend(["-s", self.adb_serial])
        return cmd

    def run_adb_command(self, args, capture_binary=False, timeout=15):
        cmd = self._adb_base() + args
        try:
            if capture_binary:
                result = subprocess.run(cmd, capture_output=True, timeout=timeout)
            else:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            raise RuntimeError(f"ADB executable not found: {self.adb_path}")
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"ADB command timed out: {' '.join(cmd)}")

        if result.returncode != 0:
            err = result.stderr
            if isinstance(err, bytes):
                err = err.decode("utf-8", "ignore")
            raise RuntimeError(f"ADB failed: {' '.join(cmd)}\n{err}")
        return result.stdout

    def is_device_connected(self):
        try:
            out = self.run_adb_command(["devices"])
        except Exception as e:
            print(f"[Controller] Device check failed: {e}")
            return False
        lines = [l.strip() for l in out.strip().splitlines()[1:] if l.strip()]
        devices = [l for l in lines if "\tdevice" in l]
        if not devices:
            return False
        if self.adb_serial:
            return any(self.adb_serial in d for d in devices)
        return True

    def take_screenshot(self, save=True):
        raw = self.run_adb_command(
            ["exec-out", "screencap", "-p"], capture_binary=True, timeout=20
        )
        if not raw:
            raise RuntimeError("Empty screenshot from ADB")
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            fixed = raw.replace(b"\r\n", b"\n")
            arr = np.frombuffer(fixed, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Failed to decode screenshot from ADB")
        if save:
            cv2.imwrite(self.screenshot_path, img)
        return img

    def tap(self, x, y, hold_ms=0):
        x, y = int(x), int(y)
        if hold_ms > 30:
            # Long press via swipe to the SAME point - this produces a real
            # DOWN ... hold ... UP sequence that some games require.
            self.run_adb_command([
                "shell", "input", "swipe",
                str(x), str(y), str(x), str(y), str(int(hold_ms)),
            ])
        else:
            self.run_adb_command(["shell", "input", "tap", str(x), str(y)])
        time.sleep(self.tap_delay)

    def swipe(self, x1, y1, x2, y2, duration_ms=300):
        self.run_adb_command([
            "shell", "input", "swipe",
            str(int(x1)), str(int(y1)),
            str(int(x2)), str(int(y2)),
            str(int(duration_ms))
        ])

    def get_screen_size(self):
        out = self.run_adb_command(["shell", "wm", "size"])
        for token in out.split():
            if "x" in token and token.replace("x", "").isdigit():
                w, h = token.split("x")
                return int(w), int(h)
        return None
