"""
Run arrowhead detection on a screenshot, print summary, save overlay.
Usage:
  python test_scan.py            # take a fresh screenshot via ADB
  python test_scan.py --input file.png
"""
import argparse
import json

import cv2

from controller import Controller
from arrowhead_scanner import ArrowheadScanner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--input", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["debug"] = True

    if args.input:
        screenshot = cv2.imread(args.input)
        if screenshot is None:
            print(f"could not read {args.input}")
            return
    else:
        controller = Controller(config)
        if not controller.is_device_connected():
            print("adb device not connected")
            return
        screenshot = controller.take_screenshot(save=False)
        cv2.imwrite("scan_input.png", screenshot)

    scanner = ArrowheadScanner(config)
    arrows = scanner.scan(screenshot)
    arrows.sort(key=lambda a: (a["tip"][1], a["tip"][0]))

    clear = sum(1 for a in arrows if not a["blocked"])
    blocked = sum(1 for a in arrows if a["blocked"])
    print(f"detected {len(arrows)} arrows  clear={clear}  blocked={blocked}")
    for i, a in enumerate(arrows):
        print(f"  {i:>3} {a['direction']:<5} "
              f"tip=({a['tip'][0]:.0f},{a['tip'][1]:.0f}) "
              f"score={a['score']:.2f} "
              f"{'BLOCKED' if a['blocked'] else 'clear'}")

    with open("scan_arrows.json", "w", encoding="utf-8") as f:
        json.dump(arrows, f, indent=2)
    print("overlay -> debug/arrowhead_overlay.png")
    print("data    -> scan_arrows.json")


if __name__ == "__main__":
    main()
