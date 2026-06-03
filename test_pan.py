"""
Pan reliability test. Tries different swipe parameters and reports which
ones actually shift the screen content. Saves before/after screenshots so
you can confirm visually.
"""
import argparse
import json
import time

import cv2
import numpy as np

from controller import Controller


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
        "left": int(dark[200:h - 200, :band].sum()),
        "right": int(dark[200:h - 200, -band:].sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)
    controller = Controller(config)
    size = controller.get_screen_size() or (720, 1280)
    sw, sh = size
    print(f"screen {sw}x{sh}")

    # Each config: (description, x1, y1, x2, y2, duration_ms)
    cfgs = [
        ("right edge mid quick",     sw - 30, sh // 2, 30, sh // 2, 200),
        ("right edge mid normal",    sw - 30, sh // 2, 30, sh // 2, 500),
        ("right edge mid slow",      sw - 30, sh // 2, 30, sh // 2, 1000),
        ("right edge top quick",     sw - 30, 250,     30, 250,     200),
        ("right edge top slow",      sw - 30, 250,     30, 250,     800),
        ("right mid short fast",     sw - 60, sh // 2, sw // 2, sh // 2, 150),
        ("right mid short slow",     sw - 60, sh // 2, sw // 2, sh // 2, 600),
        ("safe band y=200 fast",     sw - 30, 200,     30, 200,     150),
        ("safe band y=180 slow",     sw - 30, 180,     30, 180,     900),
        ("very slow large",          sw - 20, sh // 2, 20, sh // 2, 1500),
    ]

    print('please make sure the puzzle is visible and extends off the right.')
    input("press Enter to start tests... ")

    before = controller.take_screenshot(save=False)
    cv2.imwrite("pan_test_baseline.png", before)
    b_edges = edge_score(before)
    print(f"baseline edges: L={b_edges['left']} R={b_edges['right']}")

    for i, (desc, x1, y1, x2, y2, dur) in enumerate(cfgs):
        print(f"\n[{i + 1}/{len(cfgs)}] {desc}")
        print(f"  swipe ({x1},{y1}) -> ({x2},{y2})  duration={dur}ms")
        b = controller.take_screenshot(save=False)
        controller.swipe(x1, y1, x2, y2, dur)
        time.sleep(0.8)
        a = controller.take_screenshot(save=False)
        d = diff_score(b, a)
        be = edge_score(b)
        ae = edge_score(a)
        print(f"  diff={d:.4f}  edges before L={be['left']} R={be['right']}  "
              f"after L={ae['left']} R={ae['right']}")
        cv2.imwrite(f"pan_test_{i + 1:02d}_before.png", b)
        cv2.imwrite(f"pan_test_{i + 1:02d}_after.png", a)
        if d > 0.02:
            print("  ** screen changed; check images to verify pan **")
        else:
            print("  no change (gesture not interpreted as pan)")
        # Reset puzzle position by triple-tapping somewhere benign? Skip - we
        # rely on the user to reset manually between tests if needed.
        input("press Enter for next test (or Ctrl+C to stop)... ")


if __name__ == "__main__":
    main()
