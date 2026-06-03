"""
Test real mouse-drag panning via win32. Drags inside the LDPlayer window
and verifies that the screen content shifted.
"""
import argparse
import json
import time

import cv2
import numpy as np

from controller import Controller
import win32_input


def diff_score(a, b):
    if a.shape != b.shape:
        return 1.0
    return float(np.mean(cv2.absdiff(a, b))) / 255.0


def edge_score(img, dark_threshold=150):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = gray < dark_threshold
    h, w = dark.shape
    band = 8
    return {
        "L": int(dark[200:h - 200, :band].sum()),
        "R": int(dark[200:h - 200, -band:].sum()),
    }


def run_one(controller, window_title, direction, distance_ratio, duration_ms):
    before = controller.take_screenshot(save=False)
    win32_input.mouse_pan(window_title, direction,
                          distance_ratio=distance_ratio,
                          duration_ms=duration_ms)
    time.sleep(0.6)
    after = controller.take_screenshot(save=False)
    d = diff_score(before, after)
    be, ae = edge_score(before), edge_score(after)
    return d, be, ae, before, after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--direction", choices=["left", "right", "up", "down"],
                        default="right")
    parser.add_argument("--distance", type=float, default=0.55)
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--reps", type=int, default=1)
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)
    controller = Controller(config)
    wt = config.get("emulator_window_title", "LDPlayer")
    for i in range(args.reps):
        d, be, ae, b, a = run_one(controller, wt, args.direction,
                                  args.distance, args.duration)
        print(f"[{i + 1}] dir={args.direction} dist={args.distance} "
              f"dur={args.duration}ms  diff={d:.4f}  "
              f"L:{be['L']}->{ae['L']}  R:{be['R']}->{ae['R']}")
        cv2.imwrite(f"pan_test_{i + 1:02d}_before.png", b)
        cv2.imwrite(f"pan_test_{i + 1:02d}_after.png", a)


if __name__ == "__main__":
    main()
