"""
One-shot puzzle solver.

Take ONE screenshot, detect every arrow's head AND body, build a dependency
graph (A depends on B iff B's body lies in front of A's head), topologically
sort, then tap all arrows in dependency order without rescanning.

Speeds up solving by avoiding screenshot+scan after each tap, and removes
state-tracking issues (red/blue color games).
"""
import argparse
import json
import time

import cv2
import numpy as np

from controller import Controller
from arrowhead_scanner import ArrowheadScanner, DIR_VECTOR
from zoom_controller import ZoomController


def find_puzzle_x_center(screenshot, dark_threshold=150,
                         roi_top=200, roi_bottom_skip=200):
    """Return the horizontal center of the puzzle ink in the current view, or
    None if no ink visible."""
    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    dark = gray < dark_threshold
    h, w = dark.shape
    middle = dark[roi_top:h - roi_bottom_skip, :]
    cols = np.where(middle.sum(axis=0) > 0)[0]
    if len(cols) == 0:
        return None
    return int((int(cols[0]) + int(cols[-1])) // 2)


def edge_overflow(screenshot, dark_threshold=150, roi_top=200, roi_bottom_skip=200,
                  edge_band=12, min_pixels=20):
    """Look for puzzle ink touching the screen edges (excluding header/footer UI).
    Returns dict with bools for left/right/top/bottom and the dark-pixel count
    per edge so we know which side is the most off-screen."""
    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    dark = gray < dark_threshold
    h, w = dark.shape
    top = max(0, roi_top)
    bot = max(top + 1, h - roi_bottom_skip)
    middle = dark[top:bot, :]
    left = int(middle[:, :edge_band].sum())
    right = int(middle[:, -edge_band:].sum())
    # Top/bottom bands inside the puzzle area only — exclude UI.
    top_band = dark[top:top + edge_band, :]
    bottom_band = dark[max(0, bot - edge_band):bot, :]
    top_px = int(top_band.sum())
    bottom_px = int(bottom_band.sum())
    return {
        "left": left >= min_pixels,
        "right": right >= min_pixels,
        "top": top_px >= min_pixels,
        "bottom": bottom_px >= min_pixels,
        "left_count": left,
        "right_count": right,
        "top_count": top_px,
        "bottom_count": bottom_px,
    }


def pan_screen(controller, direction, distance=None, duration_ms=500,
               window_title="LDPlayer"):
    try:
        import win32_input
        ratio = float(distance) if distance is not None else 0.35
        win32_input.mouse_pan(window_title, direction,
                              distance_ratio=ratio,
                              duration_ms=duration_ms)
    except Exception as e:
        print(f"[pan] win32 mouse_pan failed: {e}")


def stop_key_pressed(stop_char='"'):
    # Global hotkeys (END or F12) — work even when LDPlayer has focus.
    try:
        import win32_input
        if win32_input.is_key_pressed_global(win32_input.VK_END):
            return True
        if win32_input.is_key_pressed_global(win32_input.VK_F12):
            return True
    except Exception:
        pass
    # Original terminal-only stop char fallback.
    try:
        import msvcrt
    except ImportError:
        return False
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch == stop_char:
            return True
    return False


def park_mouse(window_title="LDPlayer"):
    try:
        import win32_input
        matches = win32_input.find_window(window_title)
        if not matches:
            return
        hwnd, _ = matches[0]
        left, top, _, _ = win32_input.get_window_rect(hwnd)
        win32_input.mouse_move_to(left + 5, top + 5)
    except Exception:
        pass


def wait_until_stable(controller, max_wait, check_interval, threshold):
    """Take screenshots until two consecutive ones differ less than threshold,
    or max_wait elapses. Returns the final screenshot."""
    start = time.time()
    prev = controller.take_screenshot(save=False)
    while time.time() - start < max_wait:
        time.sleep(check_interval)
        cur = controller.take_screenshot(save=False)
        diff = float(np.mean(cv2.absdiff(prev, cur))) / 255.0
        if diff < threshold:
            return cur
        prev = cur
    return prev


def arrow_moved(before, after, bbox, dark_threshold=150):
    """Return True if the arrow at bbox has 'gone' — i.e., dark pixels were
    there before but are mostly absent now. Robust against 'arrow turned red'
    (which keeps similar darkness)."""
    x, y, w, h = bbox
    pad = 4
    y1 = max(0, y - pad); y2 = min(before.shape[0], y + h + pad)
    x1 = max(0, x - pad); x2 = min(before.shape[1], x + w + pad)
    if y2 <= y1 or x2 <= x1:
        return False
    bg = cv2.cvtColor(before[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    ag = cv2.cvtColor(after[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    b_dark = (bg < dark_threshold).sum()
    a_dark = (ag < dark_threshold).sum()
    if b_dark < 10:
        return False
    return a_dark < b_dark * 0.4


def arrow_tap_position(arrow, screenshot=None, dark_threshold=150,
                       offset_x_ratio=0.0, offset_y_ratio=0.0,
                       offset_x_px=0, offset_y_px=0):
    """Compute the tap position for an arrowhead.

    Uses the dark-pixel centroid of the arrowhead bbox in the screenshot.
    The centroid naturally lands near the BASE of the arrowhead triangle
    (the wide end, where the shaft connects) — which is the correct hitbox
    area in the game:
      UP   centroid ≈ y=0.60 (lower portion, near base)
      DOWN centroid ≈ y=0.36 (upper portion, near base)
      LEFT centroid ≈ x=0.59 (right portion, near base)
      RIGHT centroid ≈ x=0.35 (left portion, near base)

    offset_x/y are additive fine-tuning; defaults are 0.
    """
    x, y, w, h = arrow["bbox"]
    cx, cy = int(x + w // 2), int(y + h // 2)
    if screenshot is not None:
        y2 = min(screenshot.shape[0], y + h)
        x2 = min(screenshot.shape[1], x + w)
        y1 = max(0, y)
        x1 = max(0, x)
        if y2 > y1 and x2 > x1:
            crop = screenshot[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            mask = gray < dark_threshold
            if mask.sum() >= 5:
                ys, xs = np.where(mask)
                cx = int(xs.mean()) + x1
                cy = int(ys.mean()) + y1
    cx += int(round(w * offset_x_ratio)) + offset_x_px
    cy += int(round(h * offset_y_ratio)) + offset_y_px
    return cx, cy


def find_arrow_bodies(screenshot, arrows, dark_threshold, roi_top, roi_bottom_skip):
    """Compute connected-component labels for the dark mask, then assign each
    arrow to its body's label by sampling just behind the tip."""
    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    binary = (gray < dark_threshold).astype(np.uint8) * 255
    h, w = binary.shape
    binary[:roi_top, :] = 0
    binary[max(0, h - roi_bottom_skip):, :] = 0
    num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
    for arrow in arrows:
        tip_x, tip_y = arrow["tip"]
        dx, dy = DIR_VECTOR[arrow["direction"]]
        arrow["body_label"] = 0
        for offset in range(3, 18):
            sx = int(round(tip_x - dx * offset))
            sy = int(round(tip_y - dy * offset))
            if 0 <= sx < w and 0 <= sy < h:
                lbl = int(labels[sy, sx])
                if lbl > 0:
                    arrow["body_label"] = lbl
                    break
    return labels


def build_dependency_graph(arrows, labels):
    h, w = labels.shape
    deps = {i: set() for i in range(len(arrows))}
    label_to_arrows = {}
    for i, a in enumerate(arrows):
        lbl = a.get("body_label", 0)
        if lbl > 0:
            label_to_arrows.setdefault(lbl, []).append(i)
    for i, a in enumerate(arrows):
        tip_x, tip_y = a["tip"]
        dx, dy = DIR_VECTOR[a["direction"]]
        my_label = a.get("body_label", 0)
        x = int(round(tip_x + dx * 6))
        y = int(round(tip_y + dy * 6))
        seen = set()
        while 0 <= x < w and 0 <= y < h:
            lbl = int(labels[y, x])
            if lbl > 0 and lbl != my_label:
                seen.add(lbl)
            x += dx
            y += dy
        for lbl in seen:
            for j in label_to_arrows.get(lbl, []):
                if j != i:
                    deps[i].add(j)
    return deps


def topo_sort(deps, n):
    in_deg = {i: len(deps[i]) for i in range(n)}
    rev = {i: [] for i in range(n)}
    for i in range(n):
        for j in deps[i]:
            rev[j].append(i)
    queue = [i for i in range(n) if in_deg[i] == 0]
    order = []
    while queue:
        node = queue.pop(0)
        order.append(node)
        for child in rev[node]:
            in_deg[child] -= 1
            if in_deg[child] == 0:
                queue.append(child)
    return order


def draw_debug(screenshot, arrows, order, labels):
    overlay = screenshot.copy()
    # Tint label regions softly
    rng = np.random.default_rng(42)
    label_colors = {}
    for a in arrows:
        lbl = a.get("body_label", 0)
        if lbl and lbl not in label_colors:
            label_colors[lbl] = rng.integers(60, 220, size=3).tolist()
    for i, idx in enumerate(order):
        a = arrows[idx]
        x, y, w, h = a["bbox"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(overlay, str(i + 1), (x, max(0, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    # Mark unordered arrows in red
    ordered_set = set(order)
    for i, a in enumerate(arrows):
        if i in ordered_set:
            continue
        x, y, w, h = a["bbox"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 220), 2)
        cv2.putText(overlay, "?", (x, max(0, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 2)
    return overlay


def solve_visible(controller, scanner, args, screenshot, arrows=None):
    """If `arrows` is provided, skip scanning. Otherwise scan now."""
    if arrows is None:
        arrows = scanner.scan(screenshot)
    if not arrows:
        return screenshot, 0
    labels = find_arrow_bodies(
        screenshot, arrows,
        scanner.dark_threshold,
        scanner.roi_top, scanner.roi_bottom_skip,
    )
    deps = build_dependency_graph(arrows, labels)
    full_order = topo_sort(deps, len(arrows))
    safe_indices = set(
        i for i, a in enumerate(arrows)
        if not a.get("off_screen_unknown", False)
        and not a.get("blocked", False)
        and a.get("color", "black") != "blue"
    )
    order = [i for i in full_order if i in safe_indices]
    n_unknown = sum(1 for a in arrows if a.get("off_screen_unknown"))
    n_blocked = sum(1 for a in arrows if a.get("blocked"))
    n_blue = sum(1 for a in arrows if a.get("color") == "blue")
    print(f"  arrows={len(arrows)} safe={len(order)} "
          f"off_screen={n_unknown} blocked={n_blocked} blue={n_blue}")
    if getattr(args, 'no_window', True) is False and hasattr(args, '_dbg_window'):
        ov = scanner.draw_overlay(screenshot, arrows)
        import cv2 as _cv
        _cv.imshow(args._dbg_window, _cv.resize(ov, (540, 960)))
        _cv.waitKey(1)
    last_screenshot = screenshot
    for i, idx in enumerate(order):
        if stop_key_pressed('"'):
            print("killed mid-pass")
            return last_screenshot, -1
        a = arrows[idx]
        tap_x, tap_y = arrow_tap_position(
            a, screenshot, scanner.dark_threshold,
            offset_x_ratio=args.tap_offset_x,
            offset_y_ratio=args.tap_offset_y,
            offset_x_px=args.tap_offset_x_px,
            offset_y_px=args.tap_offset_y_px,
        )
        controller.tap(tap_x, tap_y, hold_ms=args.tap_hold_ms)
        if args.inter_tap_delay > 0:
            time.sleep(args.inter_tap_delay)
        if args.wait_stable:
            last_screenshot = wait_until_stable(
                controller, args.stable_max_wait, 0.07, args.stable_threshold)
            if args.post_stable_extra > 0:
                time.sleep(args.post_stable_extra)
    # Rapid mode: a single wait+screenshot at the end of the batch so the
    # next pass sees the settled state.
    if not args.wait_stable:
        if args.post_batch_wait > 0:
            time.sleep(args.post_batch_wait)
        last_screenshot = controller.take_screenshot(save=False)
    return last_screenshot, len(order)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--inter-tap-delay", type=float, default=0.03)
    parser.add_argument("--tap-hold-ms", type=int, default=50)
    parser.add_argument("--wait-stable", action="store_true", default=False,
                        help="Wait for screen to stabilize between taps "
                             "(slow but cautious)")
    parser.add_argument("--stable-max-wait", type=float, default=0.8)
    parser.add_argument("--stable-threshold", type=float, default=0.003)
    parser.add_argument("--post-stable-extra", type=float, default=0.0)
    parser.add_argument("--post-batch-wait", type=float, default=0.4,
                        help="Wait once at the end of a batch for animations")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-zoom", action="store_true")
    parser.add_argument("--input", default=None,
                        help="Solve from existing image instead of capturing")
    parser.add_argument("--tap-offset-x", type=float, default=0.0,
                        help="Tap shift as fraction of arrowhead bbox WIDTH "
                             "(positive=right)")
    parser.add_argument("--tap-offset-y", type=float, default=0.0,
                        help="Tap shift as fraction of arrowhead bbox HEIGHT "
                             "(positive=down)")
    parser.add_argument("--tap-offset-x-px", type=int, default=0,
                        help="Absolute pixel x offset added on top")
    parser.add_argument("--tap-offset-y-px", type=int, default=0,
                        help="Absolute pixel y offset added on top")
    parser.add_argument("--pan", action="store_true",
                        help="Force pan mode (otherwise auto-detected)")
    parser.add_argument("--no-pan", action="store_true",
                        help="Force-disable pan mode")
    parser.add_argument("--max-pan-passes", type=int, default=40)
    parser.add_argument("--pan-distance", type=float, default=0.35)
    parser.add_argument("--pan-duration-ms", type=int, default=500)
    parser.add_argument("--no-progress-threshold", type=int, default=1)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--show-touches", action="store_true",
                        help="Enable Android show_touches overlay during run")
    parser.add_argument("--per-tap-check", action="store_true",
                        help="After each tap, screenshot and check if the "
                             "arrow region actually changed; report failures")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["debug"] = True

    if args.input:
        screenshot = cv2.imread(args.input)
        if screenshot is None:
            print("could not read input image")
            return
        controller = None
    else:
        controller = Controller(config)
        if not controller.is_device_connected():
            print("adb device not connected")
            return
        if not args.skip_zoom:
            zoom = ZoomController(config, controller)
            print("zoom out...")
            zoom.zoom_out()
            time.sleep(0.4)
        park_mouse(config.get("emulator_window_title", "LDPlayer"))
        time.sleep(0.2)
        screenshot = controller.take_screenshot(save=False)
        cv2.imwrite("oneshot_input.png", screenshot)

    scanner = ArrowheadScanner(config)
    arrows = scanner.detect_arrowheads(screenshot)
    print(f"detected {len(arrows)} arrows")
    if not arrows:
        print("no arrows -> aborting")
        return

    labels = find_arrow_bodies(
        screenshot, arrows,
        scanner.dark_threshold,
        scanner.roi_top, scanner.roi_bottom_skip,
    )
    no_body = sum(1 for a in arrows if a.get("body_label", 0) == 0)
    if no_body:
        print(f"warning: {no_body} arrows have no body label")

    deps = build_dependency_graph(arrows, labels)
    order = topo_sort(deps, len(arrows))
    print(f"topo order resolved {len(order)}/{len(arrows)} arrows")

    overlay = draw_debug(screenshot, arrows, order, labels)
    cv2.imwrite("oneshot_overlay.png", overlay)
    print("saved oneshot_overlay.png (green=ordered, red=cycle/unresolved)")

    if controller is None or args.dry_run:
        print("dry-run, not tapping")
        return

    if args.show_touches:
        print("enabling android show_touches overlay")
        try:
            controller.run_adb_command(
                ["shell", "settings", "put", "system", "show_touches", "1"])
        except Exception as e:
            print(f"  could not enable show_touches: {e}")

    # Auto-detect: does the puzzle fit on screen?
    if not args.no_pan and not args.pan:
        if screenshot is None:
            screenshot = controller.take_screenshot(save=False)
        _e = edge_overflow(
            screenshot, scanner.dark_threshold,
            scanner.roi_top, scanner.roi_bottom_skip,
        )
        if _e["left"] or _e["right"]:
            print(f"puzzle extends off-screen (L={_e['left_count']} "
                  f"R={_e['right_count']}); enabling pan mode")
            args.pan = True
        else:
            print("puzzle fits on screen; pan mode not needed")

    if args.pan:
        print('=== panning mode === (press " in terminal to stop)')
        t0 = time.time()
        wt = config.get("emulator_window_title", "LDPlayer")
        if not args.no_window:
            cv2.namedWindow("pan debug", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("pan debug", 540, 960)
            args._dbg_window = "pan debug"

        def take():
            park_mouse(wt)
            time.sleep(0.15)
            return controller.take_screenshot(save=False)

        def edges_of(sc):
            return edge_overflow(
                sc, scanner.dark_threshold,
                scanner.roi_top, scanner.roi_bottom_skip,
            )

        def pan_to_extreme(side, max_steps=15):
            """Pan in `side` direction until that edge of the screen becomes
            clean. Detects if a pan had no effect and gives up early."""
            prev_count = None
            no_change = 0
            for _ in range(max_steps):
                if stop_key_pressed('"'):
                    return None
                sc = take()
                e2 = edges_of(sc)
                cnt = e2["left_count"] if side == "left" else e2["right_count"]
                print(f"  pan-to-{side}: L={e2['left_count']} R={e2['right_count']}")
                if side == "left" and not e2["left"]:
                    return sc
                if side == "right" and not e2["right"]:
                    return sc
                if prev_count is not None and abs(cnt - prev_count) < 5:
                    no_change += 1
                    if no_change >= 2:
                        print(f"  pan-to-{side} not moving the view; aborting")
                        return None
                else:
                    no_change = 0
                prev_count = cnt
                pan_screen(controller, side, args.pan_distance, window_title=wt)
                time.sleep(0.7)
            return None

        # Pick the initial extreme: the one that's NEARER right now. If we
        # already have one edge clean, start there.
        current = take()
        e = edges_of(current)
        print(f"start edges  L={e['left_count']}  R={e['right_count']}")
        if e["left"] and not e["right"]:
            side = "right"  # already at right extreme
        elif e["right"] and not e["left"]:
            side = "left"   # already at left extreme
        else:
            # Both sides have content -> pan to the closer extreme.
            side = "left" if e["left_count"] <= e["right_count"] else "right"
            print(f"in the middle; first pan to {side} extreme")
            pan_to_extreme(side)

        print(f"starting solving at {side} extreme")
        no_progress_streak = 0

        # Multi-sweep: at each position pan stepwise across the puzzle.
        # Each sweep traverses extreme to extreme. Track arrow count at the
        # start of each sweep to detect global stuck.
        sweep_dir = "right" if side == "left" else "left"  # initial sweep direction
        sweeps_done = 0
        max_sweeps = 6
        last_sweep_total = None
        pass_n = 0
        while pass_n < args.max_pan_passes and sweeps_done < max_sweeps:
            pass_n += 1
            if stop_key_pressed('"'):
                print(f"killed at start of pass {pass_n}")
                break
            current = take()
            arrows = scanner.scan(current)
            e = edges_of(current)
            initial_count = len(arrows)
            print(f"\n[pass {pass_n} side={side} sweep_dir={sweep_dir}]  "
                  f"edges L={e['left_count']} R={e['right_count']}  "
                  f"arrows={initial_count}")

            if initial_count == 0 and not e["left"] and not e["right"]:
                print("puzzle finished")
                break

            if arrows:
                current, n_solved = solve_visible(
                    controller, scanner, args, current, arrows=arrows)
                if n_solved == -1:
                    break

            current = take()
            e_after = edges_of(current)
            print(f"  after solve: L={e_after['left_count']} "
                  f"R={e_after['right_count']}")

            # Decide next move: step in sweep_dir if that edge has content.
            # Otherwise we've reached an extreme; reverse and count a sweep.
            target_edge_has_content = (
                e_after["right"] if sweep_dir == "right" else e_after["left"]
            )
            opposite_edge_has_content = (
                e_after["left"] if sweep_dir == "right" else e_after["right"]
            )

            if target_edge_has_content:
                print(f"  step pan -> {sweep_dir}")
                pan_screen(controller, sweep_dir, args.pan_distance,
                           duration_ms=args.pan_duration_ms,
                           window_title=wt)
                time.sleep(0.5)
                side = sweep_dir  # we drifted that way
            else:
                # Reached extreme on sweep_dir side. End of half-sweep.
                sweeps_done += 1
                final_sc = take()
                final_arrows = scanner.scan(final_sc)
                final_e = edges_of(final_sc)
                print(f"  end of half-sweep #{sweeps_done}: "
                      f"arrows here={len(final_arrows)} "
                      f"L={final_e['left_count']} R={final_e['right_count']}")
                if not final_arrows and not opposite_edge_has_content:
                    print("puzzle finished")
                    break
                if last_sweep_total is not None and \
                        len(final_arrows) >= last_sweep_total:
                    stuck_count = getattr(args, "_stuck_count", 0) + 1
                    args._stuck_count = stuck_count
                    if stuck_count >= 3:
                        print("no decrease across 3 sweeps; stopping")
                        break
                else:
                    args._stuck_count = 0
                last_sweep_total = len(final_arrows)

                # NEW: re-center the view at the end of each half-sweep.
                # Pan toward whichever side still has off-screen content so
                # the puzzle becomes (more) centered.
                if final_e["left"] and final_e["right"]:
                    # already in middle-ish
                    pass
                elif final_e["right"] and not final_e["left"]:
                    # at right extreme: nudge left to center
                    print("  centering: nudge left")
                    pan_screen(controller, "right", args.pan_distance * 0.5,
                               duration_ms=args.pan_duration_ms,
                               window_title=wt)
                    time.sleep(0.4)
                elif final_e["left"] and not final_e["right"]:
                    print("  centering: nudge right")
                    pan_screen(controller, "left", args.pan_distance * 0.5,
                               duration_ms=args.pan_duration_ms,
                               window_title=wt)
                    time.sleep(0.4)

                sweep_dir = "left" if sweep_dir == "right" else "right"
                print(f"  reverse sweep direction -> {sweep_dir}")

        print(f"\ntotal {time.time() - t0:.1f}s")
        if args.show_touches:
            try:
                controller.run_adb_command(
                    ["shell", "settings", "put", "system", "show_touches", "0"])
            except Exception:
                pass
        return

    print('\ntapping in dependency order. press " to abort\n')
    t0 = time.time()
    failures = []
    last_screenshot = screenshot
    for i, idx in enumerate(order):
        if stop_key_pressed('"'):
            print("killed")
            break
        a = arrows[idx]
        tap_x, tap_y = arrow_tap_position(
            a, screenshot, scanner.dark_threshold,
            offset_x_ratio=args.tap_offset_x,
            offset_y_ratio=args.tap_offset_y,
            offset_x_px=args.tap_offset_x_px,
            offset_y_px=args.tap_offset_y_px,
        )
        print(f"  {i + 1:>3}/{len(order)}  {a['direction']:<5} ({tap_x},{tap_y})", end="")
        before = last_screenshot
        controller.tap(tap_x, tap_y, hold_ms=args.tap_hold_ms)
        time.sleep(args.inter_tap_delay)

        if args.wait_stable:
            now = wait_until_stable(controller, args.stable_max_wait,
                                    0.07, args.stable_threshold)
            if args.post_stable_extra > 0:
                time.sleep(args.post_stable_extra)
        else:
            now = controller.take_screenshot(save=False)

        if args.per_tap_check:
            ok = arrow_moved(before, now, a["bbox"], scanner.dark_threshold)
            print(f"  {'OK' if ok else 'FAIL'}")
            if not ok:
                failures.append({
                    "step": i + 1, "tap": (tap_x, tap_y),
                    "bbox": list(a["bbox"]), "direction": a["direction"],
                })
        else:
            print()
        last_screenshot = now
    print(f"\nfinished in {time.time() - t0:.1f}s")

    if args.per_tap_check:
        print(f"failed taps: {len(failures)}")
        if failures:
            print("opening final state with failures marked")
            final = controller.take_screenshot(save=False)
            for f in failures:
                x, y, w, h = f["bbox"]
                cv2.rectangle(final, (x, y), (x + w, y + h), (0, 0, 220), 3)
                cv2.putText(final, f"#{f['step']}", (x, max(0, y - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 2)
                tx, ty = f["tap"]
                cv2.drawMarker(final, (tx, ty), (0, 255, 255),
                               cv2.MARKER_CROSS, 16, 2)
            cv2.imwrite("oneshot_failures.png", final)
            print("saved oneshot_failures.png")

    if args.show_touches:
        try:
            controller.run_adb_command(
                ["shell", "settings", "put", "system", "show_touches", "0"])
        except Exception:
            pass


if __name__ == "__main__":
    main()
