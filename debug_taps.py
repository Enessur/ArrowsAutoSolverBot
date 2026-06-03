"""
debug_taps.py  —  Tap-position debugger  (NO real taps, NO game interaction)

Captures the current screen (or loads an existing PNG), detects every arrow,
computes where solve_global would tap each one, and draws the results.

Output files:
  debug_taps_full.png   full stitched view with all taps overlaid
  debug_taps_zoom.png   per-arrow 4x-zoom grid

Colour legend:
  GREEN  circle   tap is INSIDE the arrowhead bbox             (good)
  YELLOW circle   tap is inside but < 3 px from bbox edge      (risky)
  RED    circle   tap is OUTSIDE the arrowhead bbox            (MISS)
  CYAN   cross    template tip position
  WHITE  rect     arrowhead bounding box
  number          topo-sort tap order

Usage (puzzle must be visible, zoomed out):
    python debug_taps.py
    python debug_taps.py --from-file global_stitched.png
    python debug_taps.py --tap-offset-y 0.1
"""

import argparse
import json
import sys
import time

import cv2
import numpy as np

from controller import Controller
from arrowhead_scanner import ArrowheadScanner, TIP_OFFSETS
from zoom_controller import ZoomController
from solve_oneshot import (
    arrow_tap_position,
    find_arrow_bodies,
    build_dependency_graph,
    topo_sort,
    pan_screen,
    edge_overflow,
)
from puzzle_map import PuzzleMap

# ── colours (BGR) ────────────────────────────────────────────────────────────
C_GOOD   = (50, 205, 50)
C_RISKY  = (0, 215, 255)
C_MISS   = (30, 30, 220)
C_TIP    = (255, 200, 0)
C_BOX    = (200, 200, 200)
FONT     = cv2.FONT_HERSHEY_SIMPLEX


def tap_status(tx, ty, bx, by, bw, bh, margin=3):
    inside = (bx <= tx < bx + bw) and (by <= ty < by + bh)
    if not inside:
        return "miss"
    near = (tx - bx < margin or bx + bw - tx < margin or
            ty - by < margin or by + bh - ty < margin)
    return "risky" if near else "good"


def annotate(img, tap_x, tap_y, bx, by, bw, bh, tip_x, tip_y, label):
    status = tap_status(tap_x, tap_y, bx, by, bw, bh)
    col = {"good": C_GOOD, "risky": C_RISKY, "miss": C_MISS}[status]

    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), C_BOX, 1)

    tx, ty = int(tip_x), int(tip_y)
    cv2.line(img, (tx - 5, ty), (tx + 5, ty), C_TIP, 1)
    cv2.line(img, (tx, ty - 5), (tx, ty + 5), C_TIP, 1)

    cv2.circle(img, (tap_x, tap_y), 5, col, -1)
    cv2.circle(img, (tap_x, tap_y), 5, (0, 0, 0), 1)

    lx, ly = tap_x + 7, tap_y - 3
    cv2.putText(img, label, (lx + 1, ly + 1), FONT, 0.32, (0, 0, 0), 1)
    cv2.putText(img, label, (lx,     ly),     FONT, 0.32, (255, 255, 255), 1)

    return status


def zoom_grid(arrows_data, sc):
    if not arrows_data:
        return None
    cw, ch = 84, 84
    cols = 10
    rows = (len(arrows_data) + cols - 1) // cols
    grid = np.full((rows * ch, cols * cw, 3), 40, dtype=np.uint8)

    for i, d in enumerate(arrows_data):
        r, c = divmod(i, cols)
        bx, by, bw, bh = [int(v) for v in d["bbox"]]
        tap_x, tap_y = d["tap"]
        tip_x, tip_y = d["tip"]
        status = d["status"]
        col = {"good": C_GOOD, "risky": C_RISKY, "miss": C_MISS}[status]

        pad = 8
        x1 = max(0, bx - pad); y1 = max(0, by - pad)
        x2 = min(sc.shape[1], bx + bw + pad)
        y2 = min(sc.shape[0], by + bh + pad)
        crop = sc[y1:y2, x1:x2].copy()

        inner_w, inner_h = cw - 4, ch - 18
        cell = cv2.resize(crop, (inner_w, inner_h),
                          interpolation=cv2.INTER_NEAREST)
        sx = inner_w / max(1, x2 - x1)
        sy = inner_h / max(1, y2 - y1)

        # bbox
        cx1 = int((bx - x1) * sx); cy1 = int((by - y1) * sy)
        cx2 = int((bx + bw - x1) * sx); cy2 = int((by + bh - y1) * sy)
        cv2.rectangle(cell, (cx1, cy1), (cx2, cy2), C_BOX, 1)

        # tip
        ttx = int((tip_x - x1) * sx); tty = int((tip_y - y1) * sy)
        cv2.line(cell, (ttx - 3, tty), (ttx + 3, tty), C_TIP, 1)
        cv2.line(cell, (ttx, tty - 3), (ttx, tty + 3), C_TIP, 1)

        # tap
        ptx = max(1, min(inner_w - 2, int((tap_x - x1) * sx)))
        pty = max(1, min(inner_h - 2, int((tap_y - y1) * sy)))
        cv2.circle(cell, (ptx, pty), 4, col, -1)
        cv2.circle(cell, (ptx, pty), 4, (0, 0, 0), 1)

        gy, gx = r * ch, c * cw
        grid[gy + 2:gy + 2 + inner_h, gx + 2:gx + 2 + inner_w] = cell

        lbl = f"#{d['order']} {d['dir'][0]} {status[0].upper()}"
        cv2.putText(grid, lbl, (gx + 2, gy + 2 + inner_h + 11),
                    FONT, 0.28, col, 1)

    return grid


def do_map(controller, scanner, args, wt):
    pm = PuzzleMap()
    sc = controller.take_screenshot(save=False)
    arrows = scanner.scan(sc)
    pm.add_view(sc, arrows, scanner.dark_threshold)
    print(f"[map] initial: {len(arrows)} arrows")

    for _ in range(args.max_map_steps):
        e = edge_overflow(sc, scanner.dark_threshold,
                          scanner.roi_top, scanner.roi_bottom_skip)
        if not e["left"]:
            break
        pan_screen(controller, "left", args.pan_distance,
                   duration_ms=args.pan_duration_ms, window_title=wt)
        time.sleep(0.40)
        sc = controller.take_screenshot(save=False)
        pm.add_view(sc, scanner.scan(sc), scanner.dark_threshold)

    for _ in range(args.max_map_steps):
        e = edge_overflow(sc, scanner.dark_threshold,
                          scanner.roi_top, scanner.roi_bottom_skip)
        if not e["right"]:
            break
        pan_screen(controller, "right", args.pan_distance,
                   duration_ms=args.pan_duration_ms, window_title=wt)
        time.sleep(0.40)
        sc = controller.take_screenshot(save=False)
        pm.add_view(sc, scanner.scan(sc), scanner.dark_threshold)

    return pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",          default="config.json")
    ap.add_argument("--from-file",       default=None,
                    help="Use this PNG instead of live capture")
    ap.add_argument("--tap-offset-x",    type=float, default=0.0)
    ap.add_argument("--tap-offset-y",    type=float, default=0.0)
    ap.add_argument("--tap-offset-x-px", type=int,   default=0)
    ap.add_argument("--tap-offset-y-px", type=int,   default=0)
    ap.add_argument("--pan-distance",    type=float, default=0.32)
    ap.add_argument("--pan-duration-ms", type=int,   default=550)
    ap.add_argument("--max-map-steps",   type=int,   default=20)
    ap.add_argument("--skip-zoom",       action="store_true")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    wt = config.get("emulator_window_title", "LDPlayer")

    controller = Controller(config)
    scanner    = ArrowheadScanner(config)
    zoom       = ZoomController(config, controller)

    # ── get composite ────────────────────────────────────────────────────────
    if args.from_file:
        sc_raw = cv2.imread(args.from_file)
        if sc_raw is None:
            sys.exit(f"Cannot read: {args.from_file}")
        pm = PuzzleMap()
        pm.add_view(sc_raw, scanner.scan(sc_raw), scanner.dark_threshold)
        print(f"[debug] loaded {args.from_file}")
    else:
        print("[debug] zooming out and mapping…")
        if not args.skip_zoom:
            zoom.zoom_out()
            time.sleep(0.4)
        pm = do_map(controller, scanner, args, wt)

    composite, origin = pm.stitched_screenshot()
    if composite is None:
        sys.exit("No map data — is a puzzle on screen?")
    cv2.imwrite("global_stitched.png", composite)
    ox, oy = origin
    H, W = composite.shape[:2]
    print(f"[debug] composite {W}×{H}  origin={origin}")

    # ── collect unique arrows in composite coords ─────────────────────────
    # pm.arrows_global has global_tip and global_bbox already computed.
    unique = []
    for a in pm.arrows_global:
        gx, gy = a["global_tip"]
        if any(abs(gx - u["global_tip"][0]) < 15 and
               abs(gy - u["global_tip"][1]) < 15 for u in unique):
            continue
        # Translate global coords → composite pixel coords
        px = int(gx - ox)
        py = int(gy - oy)
        gbx, gby, bw, bh = [int(v) for v in a["global_bbox"]]
        comp_bx = gbx - int(ox)
        comp_by = gby - int(oy)
        unique.append({
            "direction":  a["direction"],
            "global_tip": (gx, gy),
            "bbox":       [comp_bx, comp_by, bw, bh],
            "tip":        [float(px), float(py)],
            "score":      a.get("score", 0),
        })

    print(f"[debug] {len(unique)} unique arrows")

    # ── topo sort ────────────────────────────────────────────────────────────
    labels    = find_arrow_bodies(composite, unique, scanner.dark_threshold,
                                  scanner.roi_top, scanner.roi_bottom_skip)
    dep_graph = build_dependency_graph(unique, labels)
    idx_order = topo_sort(dep_graph, len(unique))
    order     = [unique[i] for i in idx_order]
    print(f"[debug] topo order: {len(order)} arrows")

    # ── compute tap positions & draw ─────────────────────────────────────────
    vis = composite.copy()
    arrows_data = []
    counts = {"good": 0, "risky": 0, "miss": 0}

    for seq, a in enumerate(order):
        tap_x, tap_y = arrow_tap_position(
            a, composite, scanner.dark_threshold,
            offset_x_ratio=args.tap_offset_x,
            offset_y_ratio=args.tap_offset_y,
            offset_x_px=args.tap_offset_x_px,
            offset_y_px=args.tap_offset_y_px,
        )
        bx, by, bw, bh = [int(v) for v in a["bbox"]]
        tip_x, tip_y = a["tip"]
        label = str(seq + 1)
        status = annotate(vis, tap_x, tap_y,
                          bx, by, bw, bh, tip_x, tip_y, label)
        counts[status] += 1
        arrows_data.append({
            "order":  seq + 1,
            "dir":    a["direction"],
            "bbox":   [bx, by, bw, bh],
            "tip":    [tip_x, tip_y],
            "tap":    (tap_x, tap_y),
            "status": status,
        })

    # ── print summary ────────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  TAP AUDIT  ({len(arrows_data)} arrows, offset_y={args.tap_offset_y})")
    print(f"{'─'*55}")
    print(f"  GREEN  inside bbox          : {counts['good']}")
    print(f"  YELLOW near edge (<3px)     : {counts['risky']}")
    print(f"  RED    outside bbox (MISS)  : {counts['miss']}")

    misses = [d for d in arrows_data if d["status"] == "miss"]
    if misses:
        print(f"\n  MISSES detail:")
        for d in misses:
            bx, by, bw, bh = [int(v) for v in d["bbox"]]
            tx, ty = d["tap"]
            off_x = max(0, bx - tx, tx - (bx + bw))
            off_y = max(0, by - ty, ty - (by + bh))
            print(f"    #{d['order']:>3} {d['dir']:<5}  "
                  f"tap=({tx},{ty})  bbox=({bx},{by},{bw},{bh})  "
                  f"overshoot=({off_x},{off_y})px")
    print(f"{'─'*55}")

    # ── save ─────────────────────────────────────────────────────────────────
    cv2.imwrite("debug_taps_full.png", vis)
    print(f"\n  → debug_taps_full.png  (full stitched view)")

    grid = zoom_grid(arrows_data, composite)
    if grid is not None:
        cv2.imwrite("debug_taps_zoom.png", grid)
        print(f"  → debug_taps_zoom.png  (per-arrow 4× grid)")

    print(f"\nLegend on images:")
    print(f"  GREEN  = tap inside bbox")
    print(f"  YELLOW = tap near bbox edge")
    print(f"  RED    = tap OUTSIDE bbox  ← these are your misses")
    print(f"  CYAN cross = template tip")
    print(f"  number = tap order")


if __name__ == "__main__":
    main()
