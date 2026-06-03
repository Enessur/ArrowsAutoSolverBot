"""
End-to-end one-level solve test.
  1. Zoom out
  2. Loop:
       a. Take screenshot
       b. Scan arrowheads
       c. If no arrows left -> done
       d. Pick a clear arrow (smart scoring: prefer one closest to previous tap)
       e. Tap it
       f. Wait for animation
       g. Repeat
Stops on:
  - no clear arrows (stuck or level done)
  - max move budget exceeded
  - several consecutive scans with the same arrow count (no progress)
"""
import argparse
import json
import time

from controller import Controller
from arrowhead_scanner import ArrowheadScanner
from zoom_controller import ZoomController


def stop_key_pressed(stop_char='"'):
    """Non-blocking check for a single keypress on Windows. Returns True if
    the given character was pressed since the last call."""
    try:
        import msvcrt
    except ImportError:
        return False
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch == stop_char:
            return True
    return False


def arrow_tap_position(arrow):
    """Tap the bbox center, not the tip — tips can lie on the very edge of
    the in-game touch zone and miss."""
    x, y, w, h = arrow["bbox"]
    return int(x + w // 2), int(y + h // 2)


def park_mouse(window_title="LDPlayer"):
    """Move mouse off the LDPlayer canvas to avoid hover preview artifacts
    in the screenshot."""
    try:
        import win32_input
        matches = win32_input.find_window(window_title)
        if not matches:
            return
        hwnd, _ = matches[0]
        left, top, right, bottom = win32_input.get_window_rect(hwnd)
        # Park near the window's top-left, just inside the title bar area.
        win32_input.mouse_move_to(left + 5, top + 5)
    except Exception:
        pass


def pick_clear_arrow(arrows, prev_tap=None, avoid=None):
    avoid = avoid or set()
    clears = [a for a in arrows if not a["blocked"]]
    candidates = [a for a in clears
                  if (round(a["tip"][0]), round(a["tip"][1])) not in avoid]
    pool = candidates if candidates else clears
    if not pool:
        return None
    if prev_tap is None:
        return pool[0]
    px, py = prev_tap

    def dist(a):
        x, y = a["tip"]
        return (x - px) ** 2 + (y - py) ** 2
    return min(pool, key=dist)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--max-moves", type=int, default=600)
    parser.add_argument("--inter-tap-delay", type=float, default=0.03)
    parser.add_argument("--batch-wait", type=float, default=0.18)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-zoom", action="store_true")
    parser.add_argument("--fallback-threshold", type=float, default=0.58)
    parser.add_argument("--no-window", action="store_true",
                        help="Disable live debug window")
    parser.add_argument("--window-scale", type=float, default=0.55,
                        help="Live window display scale (0..1)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["debug"] = True

    controller = Controller(config)
    if not controller.is_device_connected():
        print("adb device not connected")
        return

    scanner = ArrowheadScanner(config)
    zoom = ZoomController(config, controller)

    if not args.skip_zoom:
        print("zoom-out...")
        zoom.zoom_out()
        time.sleep(0.5)

    window_title = config.get("emulator_window_title", "LDPlayer")
    original_threshold = scanner.threshold
    prev_tap = None
    same_count_streak = 0
    last_arrow_count = -1
    moves = 0
    iterations = 0
    t0 = time.time()

    def sort_for_travel(arrows, start):
        remaining = list(arrows)
        ordered = []
        cur = start
        while remaining:
            if cur is None:
                pick = remaining[0]
            else:
                cx, cy = cur
                pick = min(
                    remaining,
                    key=lambda a: (a["tip"][0] - cx) ** 2 + (a["tip"][1] - cy) ** 2,
                )
            ordered.append(pick)
            remaining.remove(pick)
            cur = (pick["tip"][0], pick["tip"][1])
        return ordered

    print('press " (double-quote) in this terminal to stop safely\n')
    stopped = False

    debug_window = None
    if not args.no_window:
        import cv2 as _cv
        debug_window = "arrows debug"
        _cv.namedWindow(debug_window, _cv.WINDOW_NORMAL)
        _cv.resizeWindow(debug_window, 540, 960)

    while moves < args.max_moves:
        if stop_key_pressed('"'):
            print('\n>>> kill switch pressed, stopping <<<')
            stopped = True
            break
        park_mouse(window_title)
        time.sleep(0.05)
        screenshot = controller.take_screenshot(save=False)

        scanner.threshold = original_threshold
        arrows = scanner.scan(screenshot)
        if not arrows:
            scanner.threshold = args.fallback_threshold
            arrows = scanner.scan(screenshot)
            if arrows:
                print(f"     fallback threshold {args.fallback_threshold} "
                      f"recovered {len(arrows)} arrows")

        n = len(arrows)
        # Targetable = anything that's not blue and not blocked. Red arrows
        # may have been "failed" before but their path can open up later.
        # Blue arrows are already solved -> don't retap, don't block.
        clears = [a for a in arrows
                  if not a["blocked"] and a.get("color", "black") != "blue"]
        n_blue = sum(1 for a in arrows if a.get("color") == "blue")
        n_red = sum(1 for a in arrows if a.get("color") == "red")
        n_black = sum(1 for a in arrows if a.get("color", "black") == "black")
        print(f"[iter {iterations:3} moves {moves:3}] "
              f"arrows={n:3} black={n_black} blue={n_blue} red={n_red} "
              f"clear-targets={len(clears):3}")
        iterations += 1

        if debug_window is not None:
            import cv2 as _cv
            overlay = scanner.draw_overlay(screenshot, arrows)
            if args.window_scale != 1.0:
                h0, w0 = overlay.shape[:2]
                overlay = _cv.resize(
                    overlay,
                    (int(w0 * args.window_scale), int(h0 * args.window_scale)),
                    interpolation=_cv.INTER_AREA,
                )
            _cv.imshow(debug_window, overlay)
            if _cv.waitKey(1) & 0xFF == 27:
                print('\n>>> ESC pressed in debug window, stopping <<<')
                stopped = True
                break

        if n == 0:
            print("no arrows detected (even with fallback) -> level likely complete")
            break

        if n == last_arrow_count:
            same_count_streak += 1
        else:
            same_count_streak = 0
        last_arrow_count = n

        if same_count_streak >= 4:
            print("no progress in 4 iterations -> stopping")
            break

        if not clears:
            print("no clear arrows this scan; waiting and re-checking")
            time.sleep(args.batch_wait * 2)
            continue

        batch = sort_for_travel(clears, prev_tap)
        print(f"     batch tap {len(batch)} arrows")
        for a in batch:
            if stop_key_pressed('"'):
                print('\n>>> kill switch pressed mid-batch, stopping <<<')
                stopped = True
                break
            tap_x, tap_y = arrow_tap_position(a)
            if not args.dry_run:
                controller.tap(tap_x, tap_y)
            prev_tap = (tap_x, tap_y)
            moves += 1
            time.sleep(args.inter_tap_delay)
            if moves >= args.max_moves:
                break
        if stopped:
            break
        time.sleep(args.batch_wait)

    print(f"\nfinished: {moves} moves in {time.time() - t0:.1f}s")
    if debug_window is not None:
        import cv2 as _cv
        _cv.destroyAllWindows()


if __name__ == "__main__":
    main()
