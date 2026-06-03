"""
Zoom test. Tries two methods:
  1) ADB pinch (two near-simultaneous swipes toward the center). Usually fails
     on LDPlayer because the emulator does not synthesize multi-touch from this.
  2) Mouse wheel via pyautogui. Finds the LDPlayer window, focuses it, moves
     the mouse to its center, scrolls the wheel.

Saves zoom_before.png and zoom_after.png so you can compare visually.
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


def try_adb_pinch(controller, sw, sh, distance, duration, repeats):
    cx, cy = sw // 2, sh // 2
    print(f"  ADB pinch: center=({cx},{cy}) distance={distance} duration={duration}ms")
    for i in range(repeats):
        controller.swipe(cx - distance, cy, cx - 30, cy, duration)
        controller.swipe(cx + distance, cy, cx + 30, cy, duration)
        time.sleep(0.4)


def try_mouse_wheel(window_title, scroll_ticks, repeats, direction="out",
                    use_ctrl=True):
    try:
        import pygetwindow as gw
        import pyautogui
    except ImportError as e:
        print(f"  Cannot import pygetwindow/pyautogui: {e}")
        return False

    windows = gw.getWindowsWithTitle(window_title)
    if not windows:
        all_titles = [w.title for w in gw.getAllWindows() if w.title]
        candidates = [t for t in all_titles
                      if "ld" in t.lower() or "player" in t.lower()
                      or "arrows" in t.lower()]
        print(f"  No window matched '{window_title}'. Candidates: {candidates}")
        return False

    w = windows[0]
    print(f"  Found window: '{w.title}' at ({w.left},{w.top}) size {w.width}x{w.height}")
    try:
        if w.isMinimized:
            w.restore()
        w.activate()
    except Exception as e:
        print(f"  activate() failed (continuing anyway): {e}")
    time.sleep(0.4)
    cx = w.left + w.width // 2
    cy = w.top + w.height // 2
    print(f"  moving mouse to ({cx},{cy})")
    pyautogui.moveTo(cx, cy, duration=0.1)
    time.sleep(0.2)

    # Direction: "out" = zoom out. With LDPlayer + Ctrl, scrolling DOWN
    # (negative scroll value in pyautogui) zooms out.
    sign = -1 if direction == "out" else 1
    if use_ctrl:
        print(f"  using Ctrl + scroll  ticks/step={scroll_ticks}  repeats={repeats}")
        pyautogui.keyDown('ctrl')
        try:
            for _ in range(repeats):
                pyautogui.scroll(sign * scroll_ticks)
                time.sleep(0.15)
        finally:
            pyautogui.keyUp('ctrl')
    else:
        print(f"  using plain scroll  ticks/step={scroll_ticks}  repeats={repeats}")
        for _ in range(repeats):
            pyautogui.scroll(sign * scroll_ticks)
            time.sleep(0.2)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--method",
                        choices=["adb", "wheel", "win32", "both"],
                        default="win32")
    parser.add_argument("--no-ctrl", action="store_true",
                        help="Send plain mouse wheel (no Ctrl modifier)")
    parser.add_argument("--wait", type=float, default=0.0,
                        help="Seconds to wait before sending input (manual focus)")
    parser.add_argument("--x-rel", type=float, default=0.6,
                        help="Cursor x position 0..1 inside the window")
    parser.add_argument("--y-rel", type=float, default=0.6,
                        help="Cursor y position 0..1 inside the window")
    parser.add_argument("--window-title", default=None,
                        help="Override emulator window title (default from config)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--scroll-ticks", type=int, default=5)
    parser.add_argument("--direction", choices=["out", "in"], default="out")
    parser.add_argument("--distance", type=int, default=None)
    parser.add_argument("--duration", type=int, default=400)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    controller = Controller(config)
    if not controller.is_device_connected():
        print("ADB device not connected; aborting.")
        return

    size = controller.get_screen_size() or (720, 1280)
    sw, sh = size
    window_title = args.window_title or config.get("emulator_window_title", "LDPlayer")

    print(f"Device screen: {sw}x{sh}, window title: '{window_title}'")
    print("Taking BEFORE screenshot...")
    before = controller.take_screenshot(save=False)
    cv2.imwrite("zoom_before.png", before)

    if args.wait > 0:
        print(f"\n>>> Waiting {args.wait}s. CLICK on the LDPlayer window NOW <<<")
        time.sleep(args.wait)

    if args.method in ("adb", "both"):
        print("\n[1/?] Trying ADB pinch...")
        distance = args.distance or min(sw, sh) // 3
        try_adb_pinch(controller, sw, sh, distance, args.duration, args.repeats)

    if args.method in ("wheel", "both"):
        print("\n[?/?] Trying mouse wheel (pyautogui)...")
        ok = try_mouse_wheel(window_title, args.scroll_ticks, args.repeats,
                             args.direction, use_ctrl=not args.no_ctrl)
        if not ok:
            print("  Mouse wheel attempt did not run cleanly. See messages above.")

    if args.method in ("win32", "both"):
        print("\n[?/?] Trying win32 SendInput Ctrl+Wheel...")
        try:
            import win32_input
            win32_input.ctrl_wheel(window_title, args.repeats, args.direction,
                                   x_rel=args.x_rel, y_rel=args.y_rel)
        except Exception as e:
            print(f"  win32 attempt failed: {e}")

    time.sleep(1.0)
    print("\nTaking AFTER screenshot...")
    after = controller.take_screenshot(save=False)
    cv2.imwrite("zoom_after.png", after)

    score = diff_score(before, after)
    print(f"\nDiff score: {score:.4f}  (0=identical, 1=fully different)")
    if score < 0.005:
        print("Pictures essentially identical -> zoom did NOT take effect.")
    else:
        print("Screen changed. Open zoom_before.png and zoom_after.png to verify.")
        print("If the board got SMALLER (more empty space around it), zoom-out worked.")
        print("If only part of the UI changed, the zoom went somewhere else; adjust.")


if __name__ == "__main__":
    main()
