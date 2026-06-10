"""
Global-memory solver.

Phase 1 (MAP): pan from current position to one extreme, then to the other,
taking screenshots and registering them into a global PuzzleMap. We end up
with a deduped list of arrows in global coordinates and a stitched global
dark mask.

Phase 2 (SOLVE): build a global dependency graph using the stitched mask
for path clarity. Topologically sort. For each arrow in order: pan so the
arrow is visible, tap. Re-scan occasionally to verify state.

This is the system the user asked for: a memory that remembers what's
off-screen, so arrows at the visible edges can be confidently solved
because we already know what's beyond.
"""
import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from controller import Controller
from arrowhead_scanner import ArrowheadScanner, DIR_VECTOR
from zoom_controller import ZoomController
from puzzle_map import PuzzleMap
from solve_oneshot import (
    stop_key_pressed, park_mouse, pan_screen, edge_overflow,
    arrow_tap_position, find_arrow_bodies, build_dependency_graph, topo_sort,
)


# Most recently OCR'd "Seviye N" text (e.g. "Seviye 64 Zor"). Updated by
# detect_via_seviye whenever it successfully reads the text.
_LAST_LEVEL_TEXT = None

# Last level NUMBER that was accepted and saved. Used to spot OCR regressions:
# if the new reading is much lower than the previous one, it's suspicious.
_LAST_SAVED_LEVEL_NUM = None

METRICS_DIR = "metrics"
METRICS_CSV = os.path.join(METRICS_DIR, "levels.csv")

UI_TEMPLATE_DIR = os.path.join("templates", "ui")
_UI_TEMPLATES = {}  # name -> grayscale template image


def _load_ui_templates():
    """Lazily load templates/ui/*.png as grayscale. Each PNG can be matched
    against a screenshot via `find_ui_template`. Returns dict {name: img}."""
    global _UI_TEMPLATES
    if _UI_TEMPLATES:
        return _UI_TEMPLATES
    if not os.path.isdir(UI_TEMPLATE_DIR):
        return _UI_TEMPLATES
    for fn in os.listdir(UI_TEMPLATE_DIR):
        if not fn.lower().endswith(".png"):
            continue
        path = os.path.join(UI_TEMPLATE_DIR, fn)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        name = os.path.splitext(fn)[0]
        _UI_TEMPLATES[name] = img
        print(f"[ui-template] loaded {name}: {img.shape[1]}x{img.shape[0]}")
    return _UI_TEMPLATES


def find_ui_template(sc, name, threshold=0.75):
    """Locate a UI template in a screenshot. Returns (x, y, score) of top-
    left match, or None if not found or template missing."""
    tpls = _load_ui_templates()
    tpl = tpls.get(name)
    if tpl is None:
        return None
    gray = cv2.cvtColor(sc, cv2.COLOR_BGR2GRAY)
    if (tpl.shape[0] >= gray.shape[0] or
            tpl.shape[1] >= gray.shape[1]):
        return None
    res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < threshold:
        return None
    return (int(max_loc[0]), int(max_loc[1]), float(max_val))


def is_puzzle_scene(sc):
    """Return True if the puzzle UI's signature buttons (back arrow + undo)
    are visible in the top-left. False if templates exist but no match.
    None if templates aren't installed yet."""
    tpls = _load_ui_templates()
    if not tpls or not any(n in tpls for n in ("back_arrow", "undo")):
        return None
    h, w = sc.shape[:2]
    top_strip = sc[:int(h * 0.18), :]
    for name in ("back_arrow", "undo"):
        hit = find_ui_template(top_strip, name, threshold=0.70)
        if hit is not None:
            return True
    return False


def is_menu_scene(sc):
    """Return True ONLY if the Arrows logo is visible. The Meydan Oku
    card also contains a blue 'Oyna' button, so matching oyna_button
    alone would yield false positives. The Arrows logo is unique to the
    level-select screen and unambiguous."""
    tpls = _load_ui_templates()
    if "arrows_logo" not in tpls:
        return None
    hit = find_ui_template(sc, "arrows_logo", threshold=0.70)
    return hit is not None


_METRICS_CSV_KEYS = [
    "timestamp", "puzzle_num", "level_text", "result", "solve_time_s",
    "map_time_s", "main_solve_time_s", "cleanup_time_s",
    "arrow_count", "view_count",
    "puzzle_w", "puzzle_h", "puzzle_aspect",
    "dir_up", "dir_down", "dir_left", "dir_right",
    "max_in_degree", "max_out_degree", "graph_depth",
    "free_starts", "components",
    "avg_in_degree",
    "pans", "retries", "skips", "cleanup_taps",
]


def _normalize_level_key(level_text):
    """Stable identifier used for dedup. Empty for missing/unreadable."""
    if not level_text:
        return ""
    return "".join(c for c in level_text.lower() if c.isalnum())


def save_level_metrics(m):
    """Write a single level's metrics. Never destroys existing data:
    duplicates are saved with a `_dup2`, `_dup3`, ... suffix so the user
    can compare runs manually. CSV always appends - analyse with pandas
    later, drop duplicates by level_text + arrow_count etc."""
    if m.get("result") != "success":
        print(f"[metrics] result={m.get('result')!r} - not saving")
        return
    if not m.get("level_text"):
        print(f"[metrics] no level_text (OCR failed) - not saving")
        return
    os.makedirs(METRICS_DIR, exist_ok=True)

    pnum = m.get("puzzle_num", 0)
    norm = _normalize_level_key(m["level_text"]) or "unknown"
    # Primary key is puzzle_num - unique even if OCR reads the wrong level.
    # Level text is secondary metadata, readable from JSON content.
    json_path = os.path.join(METRICS_DIR, f"{pnum:03d}_{norm}.json")
    is_duplicate = False  # puzzle_num guarantees uniqueness

    # Sanity-check: if this level number is much lower than the previous
    # saved level, OCR probably hit a UI element (lives counter, etc.).
    # Rule: if new_num < prev_num - 3, flag it and save the crop.
    global _LAST_SAVED_LEVEL_NUM
    try:
        m_lvl = re.search(r'\d+', m.get("level_text", "") or "")
        if m_lvl:
            new_num = int(m_lvl.group())
            if (_LAST_SAVED_LEVEL_NUM is not None
                    and new_num < _LAST_SAVED_LEVEL_NUM - 3):
                import shutil as _sh
                os.makedirs("fail_debug", exist_ok=True)
                crop_src = "seviye_text.png"
                if os.path.exists(crop_src):
                    _sh.copy(crop_src,
                             f"fail_debug/ocr_suspect_p{pnum:03d}"
                             f"_was{_LAST_SAVED_LEVEL_NUM}_got{new_num}.png")
                print(f"[metrics] ⚠  SUSPECT: prev={_LAST_SAVED_LEVEL_NUM} "
                      f"→ now={new_num} (dropped {_LAST_SAVED_LEVEL_NUM - new_num}) "
                      f"- crop saved to fail_debug/")
            _LAST_SAVED_LEVEL_NUM = new_num
    except Exception:
        pass

    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[metrics] failed to write JSON: {e}")
        return

    # CSV: always append, even duplicates. Header written if file is new.
    write_header = not os.path.exists(METRICS_CSV)
    try:
        with open(METRICS_CSV, "a", newline="", encoding="utf-8") as f:
            wri = csv.DictWriter(f, fieldnames=_METRICS_CSV_KEYS,
                                 extrasaction="ignore")
            if write_header:
                wri.writeheader()
            wri.writerow({k: m.get(k, "") for k in _METRICS_CSV_KEYS})
    except Exception as e:
        print(f"[metrics] failed writing CSV: {e}")
        return
    tag = "DUP" if is_duplicate else "NEW"
    print(f"[metrics] {tag} {m['level_text']} -> {json_path}")


def take_screenshot(controller, wt):
    park_mouse(wt)
    time.sleep(0.06)
    return controller.take_screenshot(save=False)


def map_puzzle(controller, scanner, args, wt):
    """Pan across the puzzle, collecting all arrows into a PuzzleMap."""
    pm = PuzzleMap()
    sc = take_screenshot(controller, wt)
    arrows = scanner.scan(sc)
    pm.add_view(sc, arrows, scanner.dark_threshold)
    print(f"[map] initial view: {len(arrows)} arrows at offset (0,0)")

    # Step 1: pan LEFT (drag content right so we see left content) until left
    # edge of screen has no off-screen content.
    print("[map] sweep to left extreme")
    for _ in range(args.max_map_steps):
        if stop_key_pressed('"'):
            return None
        e = edge_overflow(sc, scanner.dark_threshold,
                          scanner.roi_top, scanner.roi_bottom_skip)
        if not e["left"]:
            break
        pan_screen(controller, "left", args.pan_distance,
                   duration_ms=args.pan_duration_ms, window_title=wt)
        time.sleep(0.45)
        sc = take_screenshot(controller, wt)
        arrows = scanner.scan(sc)
        pm.add_view(sc, arrows, scanner.dark_threshold)
        print(f"  view {len(pm.views)}: offset={pm.current_offset} "
              f"arrows seen so far={len(pm.arrows_global)}")

    # Step 2: pan RIGHT all the way to right extreme.
    print("[map] sweep to right extreme")
    for _ in range(args.max_map_steps):
        if stop_key_pressed('"'):
            return None
        e = edge_overflow(sc, scanner.dark_threshold,
                          scanner.roi_top, scanner.roi_bottom_skip)
        if not e["right"]:
            break
        pan_screen(controller, "right", args.pan_distance,
                   duration_ms=args.pan_duration_ms, window_title=wt)
        time.sleep(0.45)
        sc = take_screenshot(controller, wt)
        arrows = scanner.scan(sc)
        pm.add_view(sc, arrows, scanner.dark_threshold)
        print(f"  view {len(pm.views)}: offset={pm.current_offset} "
              f"arrows seen so far={len(pm.arrows_global)}")

    # Step 3: vertical extension. Track top/bottom overflow at EVERY view
    # encountered during horizontal sweeps so we catch diagonal corners.
    def horizontal_sweep(sc_in):
        """Sweep left then right at current vertical band, registering each
        view. Returns (sc, any_top, any_bottom) - whether any view in this
        band showed top/bottom overflow."""
        sc = sc_in
        any_top = False
        any_bottom = False
        e = edge_overflow(sc, scanner.dark_threshold,
                          scanner.roi_top, scanner.roi_bottom_skip)
        if e["top"]: any_top = True
        if e["bottom"]: any_bottom = True
        for _ in range(args.max_map_steps):
            if stop_key_pressed('"'):
                return sc, any_top, any_bottom
            e = edge_overflow(sc, scanner.dark_threshold,
                              scanner.roi_top, scanner.roi_bottom_skip)
            if not e["left"]:
                break
            pan_screen(controller, "left", args.pan_distance,
                       duration_ms=args.pan_duration_ms, window_title=wt)
            time.sleep(0.40)
            sc = take_screenshot(controller, wt)
            arrows = scanner.scan(sc)
            pm.add_view(sc, arrows, scanner.dark_threshold)
            e2 = edge_overflow(sc, scanner.dark_threshold,
                               scanner.roi_top, scanner.roi_bottom_skip)
            if e2["top"]: any_top = True
            if e2["bottom"]: any_bottom = True
            print(f"  view {len(pm.views)}: offset={pm.current_offset} "
                  f"arrows={len(pm.arrows_global)} "
                  f"top={e2['top']} bot={e2['bottom']}")
        for _ in range(args.max_map_steps):
            if stop_key_pressed('"'):
                return sc, any_top, any_bottom
            e = edge_overflow(sc, scanner.dark_threshold,
                              scanner.roi_top, scanner.roi_bottom_skip)
            if not e["right"]:
                break
            pan_screen(controller, "right", args.pan_distance,
                       duration_ms=args.pan_duration_ms, window_title=wt)
            time.sleep(0.40)
            sc = take_screenshot(controller, wt)
            arrows = scanner.scan(sc)
            pm.add_view(sc, arrows, scanner.dark_threshold)
            e2 = edge_overflow(sc, scanner.dark_threshold,
                               scanner.roi_top, scanner.roi_bottom_skip)
            if e2["top"]: any_top = True
            if e2["bottom"]: any_bottom = True
            print(f"  view {len(pm.views)}: offset={pm.current_offset} "
                  f"arrows={len(pm.arrows_global)} "
                  f"top={e2['top']} bot={e2['bottom']}")
        return sc, any_top, any_bottom

    # Vertical extension disabled - current 2D mapping is unreliable.
    # Most puzzles fit horizontally; vertical can be re-enabled once the
    # phaseCorrelate-after-vertical-pan accuracy is fixed.
    need_up = False
    while need_up and len(pm.views) < args.max_map_steps * 6:
        if stop_key_pressed('"'):
            return None
        print("[map] top overflow detected - pan up + horizontal sweep")
        pan_screen(controller, "up", args.pan_distance,
                   duration_ms=args.pan_duration_ms, window_title=wt)
        time.sleep(0.40)
        sc = take_screenshot(controller, wt)
        arrows = scanner.scan(sc)
        pm.add_view(sc, arrows, scanner.dark_threshold)
        sc, row_top, _ = horizontal_sweep(sc)
        need_up = row_top

    # Downward extension also disabled.
    need_down = False
    while need_down and len(pm.views) < args.max_map_steps * 6:
        if stop_key_pressed('"'):
            return None
        print("[map] bottom overflow detected - pan down + horizontal sweep")
        pan_screen(controller, "down", args.pan_distance,
                   duration_ms=args.pan_duration_ms, window_title=wt)
        time.sleep(0.40)
        sc = take_screenshot(controller, wt)
        arrows = scanner.scan(sc)
        pm.add_view(sc, arrows, scanner.dark_threshold)
        sc, _, row_bottom = horizontal_sweep(sc)
        need_down = row_bottom

    print(f"[map] total {len(pm.arrows_global)} unique arrows across "
          f"{len(pm.views)} views")
    return pm


def detect_via_seviye(sc):
    """Find the 'Seviye N' text (small blue text) in the middle of the
    screen, scan straight down from its center until the white background
    ends - that's the top of the big Oyna button. Returns (level_text,
    tap_x, tap_y) or (None, 0, 0)."""
    h, w = sc.shape[:2]
    hsv = cv2.cvtColor(sc, cv2.COLOR_BGR2HSV)
    # Wide range: catches dark-navy text (V~80) AND bright-blue Oyna (V~220).
    blue = cv2.inRange(hsv, np.array([95, 60, 30]),
                       np.array([130, 255, 255]))
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(blue)

    # 1. Find blue text-sized blobs in the middle band of the screen.
    seviye_candidates = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 80 or area > 12000:
            continue
        if bh < 12 or bh > 90:
            continue
        cx, cy = cents[i]
        if not (h * 0.30 < cy < h * 0.65):
            continue
        if not (w * 0.15 < cx < w * 0.85):
            continue
        seviye_candidates.append((int(x), int(y), int(bw), int(bh),
                                  int(area), int(cx), int(cy)))
    if not seviye_candidates:
        return (None, 0, 0)

    # 2. Group blobs into rows by Y proximity; the row that's lowest down
    # is most likely 'Seviye N' (the row above might be 'Süper Zor' subtitle).
    seviye_candidates.sort(key=lambda c: c[6])  # by cy
    # Find the lowest-Y cluster (within ±20 px of the lowest cy)
    lowest_cy = seviye_candidates[-1][6]
    row = [c for c in seviye_candidates if abs(c[6] - lowest_cy) <= 25]
    # Bounding box of the row.
    row_x0 = min(c[0] for c in row)
    row_y0 = min(c[1] for c in row)
    row_x1 = max(c[0] + c[2] for c in row)
    row_y1 = max(c[1] + c[3] for c in row)
    seviye_cx = (row_x0 + row_x1) // 2
    seviye_bottom = row_y1
    seviye_w = row_x1 - row_x0
    if seviye_w < 30:
        return (None, 0, 0)

    # 3. Look for an additional difficulty tag line BELOW the Seviye row
    # (e.g. 'Süper Zor' in magenta, 'Zor' in blue). Extend the OCR crop
    # to cover both lines.
    diff_bottom = row_y1
    # Search a 70-px tall strip just below Seviye.
    strip = sc[row_y1:min(h, row_y1 + 70), :]
    if strip.size > 0:
        strip_gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        # Anything non-white in this strip - text of any color.
        non_white = (strip_gray < 220).astype(np.uint8) * 255
        ns, _, sstats, _ = cv2.connectedComponentsWithStats(non_white)
        diff_blobs = []
        for j in range(1, ns):
            sx, sy, sbw, sbh, sarea = sstats[j]
            if sarea < 50 or sbh < 10 or sbh > 60:
                continue
            ssx_abs = sx
            ssx_cx = ssx_abs + sbw // 2
            # Must be roughly under the seviye text horizontally.
            if abs(ssx_cx - seviye_cx) > w * 0.35:
                continue
            diff_blobs.append((sx, sy + row_y1, sbw, sbh))
        if diff_blobs:
            diff_bottom = max(b[1] + b[3] for b in diff_blobs)
    # Two separate crops - Seviye row, and difficulty row (if present).
    # Running OCR independently on each is much more reliable than a single
    # multi-line crop because the two lines often have different colours
    # / sizes / fonts which confuse tesseract when combined.
    seviye_crop = sc[max(0, row_y0 - 6):min(h, row_y1 + 6),
                     max(0, row_x0 - 12):min(w, row_x1 + 12)]
    diff_crop = None
    if diff_bottom > row_y1 + 6:
        # Use a slightly wider X range for the diff line - sometimes its
        # bounding box is a bit wider than the Seviye text.
        dx0 = max(0, row_x0 - 30)
        dx1 = min(w, row_x1 + 30)
        diff_crop = sc[row_y1 + 2:min(h, diff_bottom + 6), dx0:dx1]
    crop = seviye_crop  # legacy alias; this is the main one used below
    ocr_ok = False  # set True only if OCR found valid 'Seviye N' pattern
    try:
        cv2.imwrite("seviye_text.png", crop)
    except Exception:
        pass
    global _LAST_LEVEL_TEXT
    try:
        import pytesseract, os
        # Auto-find Tesseract on Windows if not in PATH.
        if os.name == "nt":
            for cand in [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                         r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                         os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe")]:
                if os.path.exists(cand):
                    pytesseract.pytesseract.tesseract_cmd = cand
                    break
        def _ocr_multi(img_bgr, whitelist, psm_modes=(7, 8, 13),
                       thresh_vals=(150, 170, 190, 210)):
            """Run OCR with many config combinations; return list of raw
            string results so the caller can majority-vote."""
            g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            big = cv2.resize(g, None, fx=5, fy=5,
                             interpolation=cv2.INTER_CUBIC)
            out = []
            for tv in thresh_vals:
                _, thrx = cv2.threshold(big, tv, 255,
                                        cv2.THRESH_BINARY_INV)
                for psm in psm_modes:
                    cfg = (f'--psm {psm} -c '
                           f'tessedit_char_whitelist={whitelist}')
                    try:
                        txt = pytesseract.image_to_string(thrx, config=cfg)
                        txt = txt.strip()
                        if txt:
                            out.append(txt)
                    except Exception:
                        pass
            return out

        from collections import Counter as _Counter

        # Read Seviye line with many configs and majority-vote the digits.
        seviye_raws = _ocr_multi(seviye_crop, "0123456789SeviyeSEVIYE ")
        digit_votes = []
        seviye_word_seen = False
        for raw in seviye_raws:
            if re.search(r'[Ss]eviye', raw):
                seviye_word_seen = True
            m = re.search(r'\d+', raw)
            if m:
                digit_votes.append(m.group(0))
        # Majority-vote the number.
        best_num = None
        if digit_votes:
            best_num, votes = _Counter(digit_votes).most_common(1)[0]
        # Difficulty line similarly.
        diff_text = ""
        if diff_crop is not None and diff_crop.size > 0:
            diff_raws = _ocr_multi(diff_crop, "ZorSuperSüperKolayNormal ")
            diff_candidates = []
            for raw in diff_raws:
                # Look for known difficulty words.
                m2 = re.search(
                    r'(Süper\s*Zor|Super\s*Zor|Süper|Super|Zor|Kolay|Normal)',
                    raw, re.IGNORECASE)
                if m2:
                    diff_candidates.append(m2.group(0).strip())
            if diff_candidates:
                diff_text, _ = _Counter(diff_candidates).most_common(1)[0]

        if best_num is not None and seviye_word_seen:
            level_text = f"Seviye {best_num}"
            if diff_text:
                level_text += " " + diff_text
            _LAST_LEVEL_TEXT = level_text
            ocr_ok = True
            print(f"[LEVEL] >>> {level_text} <<<  "
                  f"(digit_votes={dict(_Counter(digit_votes))} "
                  f"diff={diff_text!r})")
        elif seviye_raws:
            print(f"[LEVEL] OCR garbage ignored: raws={seviye_raws[:3]} "
                  f"(no consistent digits)")
        else:
            print(f"[LEVEL] OCR returned empty (crop in seviye_text.png)")
    except ImportError:
        print(f"[LEVEL] pytesseract not installed. Run: pip install pytesseract\n"
              f"        Also install Tesseract binary:\n"
              f"        https://github.com/UB-Mannheim/tesseract/wiki")
    except Exception as e:
        print(f"[LEVEL] OCR failed: {e}")
        print(f"        crop saved at seviye_text.png - open it to see "
              f"the level text manually")

    # If OCR didn't recognise a "Seviye N" pattern, the blue blobs we
    # picked up weren't actually the Seviye text - they were puzzle ink
    # noise. Bail out so the caller doesn't treat this as a menu screen.
    if not ocr_ok:
        return (None, 0, 0)

    # 4. Find the big blue Oyna button BELOW the difficulty tag. We use
    # HSV blue + connected components and pick the largest blob anywhere
    # below seviye+difficulty area. This naturally skips past the purple
    # 'Süper Zor' text (which isn't blue) and avoids tapping it.
    hsv = cv2.cvtColor(sc, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array([100, 120, 100]),
                            np.array([130, 255, 255]))
    blue_mask[:diff_bottom + 40, :] = 0  # zero out everything above
    blue_mask[int(h * 0.95):, :] = 0     # ignore bottom nav
    n2, _, stats2, cents2 = cv2.connectedComponentsWithStats(blue_mask)
    best_button = None
    for j in range(1, n2):
        bx, by, bw_, bh_, barea = stats2[j]
        if barea < 5000 or bh_ < 40 or bw_ < w * 0.30:
            continue
        bcx, bcy = cents2[j]
        if best_button is None or barea > best_button[0]:
            best_button = (int(barea), int(bcx), int(bcy))
    if best_button is None:
        # Seviye text was found but no big blue Oyna detected. We are
        # STILL almost certainly on a menu - just return a sensible fallback
        # tap position below the Seviye text so the rest of the pipeline
        # treats this as a menu (and the caller can still tap somewhere
        # reasonable if it wants to advance). Tap roughly 25 % down from
        # Seviye toward the bottom of the screen.
        fallback_y = int(min(h * 0.95, diff_bottom + (h - diff_bottom) * 0.45))
        return ("seviye_no_button", seviye_cx, fallback_y)
    return ("seviye_oyna", best_button[1], best_button[2])


def ocr_level_text_from_menu(sc):
    """Directly OCR the center band of the menu screen to read 'Seviye N
    [Zor / Süper Zor]'. Called when we already know we're on the menu so
    we don't need colour-based blob detection - just crop and read.

    Updates _LAST_LEVEL_TEXT on success. Saves crop to seviye_text.png."""
    global _LAST_LEVEL_TEXT
    h, w = sc.shape[:2]
    # The level card sits in the vertical middle of the screen.
    crop = sc[int(h * 0.22):int(h * 0.72), int(w * 0.05):int(w * 0.95)]
    try:
        cv2.imwrite("seviye_text.png", crop)
    except Exception:
        pass
    try:
        import pytesseract, os as _os
        if _os.name == "nt":
            for cand in [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                         r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                         _os.path.expandvars(
                             r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe")]:
                if _os.path.exists(cand):
                    pytesseract.pytesseract.tesseract_cmd = cand
                    break
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        big  = cv2.resize(gray, None, fx=3, fy=3,
                          interpolation=cv2.INTER_CUBIC)
        _, thr = cv2.threshold(big, 180, 255, cv2.THRESH_BINARY_INV)
        text = pytesseract.image_to_string(
            thr,
            config=('--psm 6 -c '
                    'tessedit_char_whitelist='
                    '0123456789SeviyeZorCaüpbn ')
        ).strip().replace("\n", " ")
        # Keep only the first "Seviye N [difficulty]" match.
        m = re.search(
            r'([Ss]eviye\s*\d+(?:\s+(?:S[uü]per\s+)?Zor)?)', text)
        if m:
            _LAST_LEVEL_TEXT = m.group(1).strip()
            print(f"[LEVEL] >>> {_LAST_LEVEL_TEXT} <<<")
        else:
            print(f"[LEVEL] center-OCR: no match in '{text}' "
                  f"(crop → seviye_text.png)")
    except ImportError:
        print("[LEVEL] pytesseract not installed.")
    except Exception as e:
        print(f"[LEVEL] center-OCR error: {e}")


def detect_menu_button(sc):
    """Detect either the blue 'Oyna' button (level select after success) or
    the light 'Yeniden Başlat' button inside the 'Can kalmadı' dialog (level
    failed). Returns (label, x, y) or (None, 0, 0)."""
    h, w = sc.shape[:2]

    # First try the Seviye-anchored path - most reliable for level-select.
    label, sx, sy = detect_via_seviye(sc)
    if label is not None:
        print(f"[menu] via Seviye-anchor -> tap at ({sx},{sy})")
        return (label, sx, sy)

    hsv = cv2.cvtColor(sc, cv2.COLOR_BGR2HSV)

    # --- Look for the bright-blue 'Oyna' button (and the same shade also
    # appears on 'Daha fazla can ekle' / 'Yeniden Başlat' header). It's a
    # strongly saturated blue.
    blue = cv2.inRange(hsv, np.array([105, 120, 120]),
                       np.array([130, 255, 255]))
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(blue)
    # Two-stage rule:
    #  1. Hard exclusion zone - Meydan Oku card in the upper-right region.
    #     Anything whose centroid lands there is NEVER tapped.
    #  2. Real Oyna lives only in the lower half AND must be larger than
    #     any decorative blue button.
    pan_center_y = h * 0.50
    excl_x_min = w * 0.45
    excl_y_max = h * 0.40
    candidates = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 4000:
            continue
        if bh < 30 or bh > 200 or bw < 180:
            continue
        cx, cy = cents[i]
        # Exclusion: upper-right Meydan Oku card zone.
        if cx > excl_x_min and cy < excl_y_max:
            continue
        # Must be in lower half (real Oyna is below the 'Arrows' logo).
        if cy < pan_center_y or cy > h * 0.95:
            continue
        candidates.append((int(area), int(cx), int(cy), int(bw), int(bh)))
    print(f"[menu] blue buttons below pan center "
          f"(y>{int(pan_center_y)}, outside upper-right zone): "
          f"{len(candidates)}")
    for a, cx, cy, bw, bh in candidates:
        print(f"        cy={cy} cx={cx} bw={bw} bh={bh} area={a}")
    if not candidates:
        # Super-fallback: widen HSV + slightly larger search zone.
        # Handles simpler menus (no Ligler/Meydan Oku cards) where
        # detect_via_seviye also fails.
        relaxed = cv2.inRange(hsv, np.array([95, 80, 80]),
                              np.array([135, 255, 255]))
        relaxed[int(h * 0.93):, :] = 0  # bottom nav off
        nr, _, sts, cts = cv2.connectedComponentsWithStats(relaxed)
        big = None
        for j in range(1, nr):
            x_, y_, bw_, bh_, ar_ = sts[j]
            if ar_ < 3000 or bh_ < 25 or bh_ > 200 or bw_ < 120:
                continue
            cx_, cy_ = cts[j]
            # Same exclusion zone - never touch upper-right Meydan Oku card.
            if cx_ > excl_x_min and cy_ < excl_y_max:
                continue
            if cy_ < h * 0.40:  # must be in lower 60% of screen
                continue
            if big is None or ar_ > big[0]:
                big = (int(ar_), int(cx_), int(cy_), int(bw_), int(bh_))
        if big is not None:
            print(f"[menu] super-fallback Oyna at ({big[1]},{big[2]}) "
                  f"bw={big[3]} bh={big[4]} area={big[0]}")
            return ("super_fallback_oyna", big[1], big[2])
    if candidates:
        candidates.sort(key=lambda c: c[0], reverse=True)
        area, cx, cy, bw, bh = candidates[0]
        # Require the chosen button to be REALLY big (the real Oyna spans
        # roughly half the screen width). If it's smaller, the bottom Oyna
        # hasn't loaded yet - wait by returning None directly so we don't
        # fall through to the white-dialog branch (which would mistakenly
        # treat the white level-select background as a 'Yeniden Başlat'
        # dialog).
        min_real_oyna_width = int(w * 0.45)
        if bw < min_real_oyna_width:
            print(f"[menu] biggest candidate too narrow ({bw}<{min_real_oyna_width}) "
                  f"- waiting for the real Oyna to appear")
            return (None, 0, 0)
        return ("oyna_or_blue_button", cx, cy)

    # --- Look for the Yeniden Başlat dialog. The dialog is a white box
    # FLOATING over a darkened puzzle. We must check that the area around
    # the white box is DARK (the dimmed-out puzzle behind it) - otherwise
    # the white level-select page background gets mistakenly classified.
    gray = cv2.cvtColor(sc, cv2.COLOR_BGR2GRAY)
    very_light = (gray > 240).astype(np.uint8) * 255
    n2, lbl2, stats2, cents2 = cv2.connectedComponentsWithStats(very_light)
    for i in range(1, n2):
        x, y, bw, bh, area = stats2[i]
        if area < 80000 or bw < w * 0.45 or bh < h * 0.20:
            continue
        cx, cy = cents2[i]
        if not (w * 0.20 < cx < w * 0.80):
            continue
        if not (h * 0.20 < cy < h * 0.80):
            continue
        # The dialog must not touch the top of the screen (page bg does).
        if y < 40:
            continue
        # Check the ring just OUTSIDE the bbox. For a real dialog the
        # surrounding pixels are dark (dimmed puzzle ~ gray < 120). For the
        # level-select page background they'd be light gray (cards) or
        # white. Require avg gray < 120 around the box.
        ring = 12
        samples = []
        if y - ring >= 0:
            samples.append(gray[max(0, y - ring):y, x:x + bw])
        if y + bh + ring <= h:
            samples.append(gray[y + bh:y + bh + ring, x:x + bw])
        if x - ring >= 0:
            samples.append(gray[y:y + bh, max(0, x - ring):x])
        if x + bw + ring <= w:
            samples.append(gray[y:y + bh, x + bw:x + bw + ring])
        if not samples:
            continue
        flat = np.concatenate([s.flatten() for s in samples if s.size])
        if flat.mean() > 120:
            # Surroundings are light - not a dialog over a dimmed puzzle.
            continue
        btn_cx = int(cx)
        btn_cy = int(y + bh - bh * 0.13)
        return ("yeniden_baslat", btn_cx, btn_cy)
    return (None, 0, 0)


def _arrow_screen_x(arrow, cur_offset):
    return arrow["global_tip"][0] - cur_offset[0]


def _arrow_screen_y(arrow, cur_offset):
    return arrow["global_tip"][1] - cur_offset[1]


def pan_until_visible(controller, wt, pm, arrow, current_offset, view_w,
                     args, margin=120, max_iters=4, min_score=0.15,
                     view_h=None):
    """Pan one step at a time toward the arrow on either axis until the tip
    is on-screen with the given margin (X) and same margin (Y if view_h set)."""
    consecutive_low_score = 0
    consecutive_no_move = 0
    last_offset = current_offset
    for it in range(max_iters):
        sx = _arrow_screen_x(arrow, current_offset)
        sy = _arrow_screen_y(arrow, current_offset)
        x_ok = margin < sx < view_w - margin
        y_ok = True
        if view_h is not None:
            y_ok = margin < sy < view_h - margin
        if x_ok and y_ok:
            return current_offset, True
        if not x_ok and (y_ok or abs(sx - view_w / 2) > abs(sy - view_h / 2
                                                            if view_h else 0)):
            direction = "right" if sx >= view_w - margin else "left"
        else:
            direction = "down" if sy >= (view_h or 0) - margin else "up"
        if stop_key_pressed('"'):
            return current_offset, False
        pan_screen(controller, direction, args.pan_distance,
                   duration_ms=args.pan_duration_ms, window_title=wt)
        time.sleep(0.35)
        sc = take_screenshot(controller, wt)
        loc, score = pm.localize_view(sc)
        if loc is None or score < min_score:
            consecutive_low_score += 1
            print(f"    pan iter {it+1}: {direction} -> low-confidence "
                  f"localize (score {score:.3f}); keeping previous offset")
            if consecutive_low_score >= 2:
                return current_offset, False
            continue
        consecutive_low_score = 0
        # Detect stuck: same offset across consecutive iters → game refuses
        # to scroll further (hit the puzzle's edge) - bail out so the caller
        # can switch to manual fallback.
        if abs(loc[0] - last_offset[0]) < 5 and abs(loc[1] - last_offset[1]) < 5:
            consecutive_no_move += 1
            print(f"    pan iter {it+1}: {direction} -> offset unchanged "
                  f"({loc}, score {score:.3f}) - game likely stuck at edge")
            if consecutive_no_move >= 2:
                return current_offset, False
        else:
            consecutive_no_move = 0
        last_offset = loc
        print(f"    pan iter {it+1}: {direction} -> offset {loc} "
              f"(score {score:.3f}, arrow screen "
              f"({int(arrow['global_tip'][0] - loc[0])},"
              f"{int(arrow['global_tip'][1] - loc[1])}))")
        current_offset = loc
    sx = _arrow_screen_x(arrow, current_offset)
    sy = _arrow_screen_y(arrow, current_offset)
    x_in = 0 < sx < view_w
    y_in = True if view_h is None else 0 < sy < view_h
    return current_offset, x_in and y_in


def solve_with_map(controller, scanner, args, pm, wt,
                   puzzle_num=0, map_time_s=0.0):
    """Use the global map to compute order and tap arrows. We re-localize
    on each tap by taking a fresh screenshot and finding visible arrows.
    """
    # Build a single big composite of the whole puzzle, then solve it as if
    # it were one giant static screenshot using the oneshot pipeline (which
    # uses connected-components to identify arrow bodies, then dependency
    # graph + topo sort). This is much more accurate than walking the dark
    # mask and matching bboxes.
    metrics = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "puzzle_num": puzzle_num,
        "level_text": _LAST_LEVEL_TEXT,
        "result": "unknown",
        "map_time_s": round(map_time_s, 2),
        "main_solve_time_s": 0.0,
        "cleanup_time_s": 0.0,
        "solve_time_s": 0.0,
        "arrow_count": 0,
        "view_count": len(pm.views),
        "puzzle_w": 0, "puzzle_h": 0, "puzzle_aspect": 0.0,
        "dir_up": 0, "dir_down": 0, "dir_left": 0, "dir_right": 0,
        "max_in_degree": 0, "max_out_degree": 0, "graph_depth": 0,
        "free_starts": 0, "components": 0, "avg_in_degree": 0.0,
        "pans": 0, "retries": 0, "skips": 0, "cleanup_taps": 0,
    }
    solve_t0 = time.time()

    composite, comp_origin = pm.stitched_screenshot()
    if composite is None:
        print("no map data; nothing to do")
        return metrics
    cv2.imwrite("global_stitched.png", composite)
    metrics["puzzle_w"] = int(composite.shape[1])
    metrics["puzzle_h"] = int(composite.shape[0])
    metrics["puzzle_aspect"] = round(composite.shape[1] / max(1, composite.shape[0]), 3)
    print(f"[solve] stitched composite {composite.shape[1]}x"
          f"{composite.shape[0]} origin={comp_origin}")

    # Also write the dark mask for visual debugging.
    mask, _ = pm.stitched_dark_mask()
    if mask is not None:
        cv2.imwrite("global_map_mask.png", (mask * 255).astype(np.uint8))

    # Convert pm.arrows_global to composite-local "tip"/"bbox" so the
    # oneshot helpers (which assume local coords) work directly. Keep the
    # original global fields so we can still navigate the live game.
    ox, oy = comp_origin
    arrows = []
    for a in pm.arrows_global:
        la = dict(a)
        gx, gy = a["global_tip"]
        la["tip"] = (float(gx - ox), float(gy - oy))
        bx, by, bw, bh = a["global_bbox"]
        la["bbox"] = [int(bx - ox), int(by - oy), int(bw), int(bh)]
        arrows.append(la)

    # roi_top/bottom_skip are 0 here because the composite's own coordinate
    # frame already includes header/footer UI; we treat the UI as just
    # another set of dark blobs whose label isn't owned by any arrow, so
    # they naturally contribute no dependencies.
    labels = find_arrow_bodies(
        composite, arrows, scanner.dark_threshold,
        roi_top=0, roi_bottom_skip=0,
    )
    deps = build_dependency_graph(arrows, labels)

    # Spatial topo sort: among arrows whose dependencies are all satisfied,
    # always pick the one closest to the previously picked arrow. We weight
    # X distance more heavily than Y because the game only pans horizontally
    # - keeping the same X range avoids costly pans.
    def spatial_topo_sort(deps, arrows):
        n = len(arrows)
        in_deg = {i: len(deps[i]) for i in range(n)}
        rev = {i: [] for i in range(n)}
        for i in range(n):
            for j in deps[i]:
                rev[j].append(i)
        ready = [i for i in range(n) if in_deg[i] == 0]
        order = []
        last_x, last_y = None, None
        while ready:
            if last_x is None:
                pick = min(ready,
                           key=lambda i: arrows[i]["global_tip"][0])
            else:
                def cost(i):
                    gx, gy = arrows[i]["global_tip"]
                    # X weighted 4x more than Y to prefer same-column work.
                    return (gx - last_x) ** 2 * 4 + (gy - last_y) ** 2
                pick = min(ready, key=cost)
            ready.remove(pick)
            order.append(pick)
            last_x, last_y = arrows[pick]["global_tip"]
            for child in rev[pick]:
                in_deg[child] -= 1
                if in_deg[child] == 0:
                    ready.append(child)
        return order

    order = spatial_topo_sort(deps, arrows)
    print(f"[solve] spatial topo order: {len(order)}/{len(arrows)} arrows")

    # --- Populate dep-graph & arrow metrics now that `arrows` and `deps`
    # are built.
    metrics["arrow_count"] = len(arrows)
    # Scanner emits direction strings in upper-case ("UP", "RIGHT", ...);
    # normalize so the count is robust to either casing.
    dir_counts = Counter(str(a["direction"]).lower() for a in arrows)
    metrics["dir_up"] = int(dir_counts.get("up", 0))
    metrics["dir_down"] = int(dir_counts.get("down", 0))
    metrics["dir_left"] = int(dir_counts.get("left", 0))
    metrics["dir_right"] = int(dir_counts.get("right", 0))
    if deps:
        in_degs = [len(deps[i]) for i in range(len(arrows))]
        out_degs = [0] * len(arrows)
        for i in range(len(arrows)):
            for j in deps[i]:
                out_degs[j] += 1
        metrics["max_in_degree"] = int(max(in_degs)) if in_degs else 0
        metrics["max_out_degree"] = int(max(out_degs)) if out_degs else 0
        metrics["free_starts"] = int(sum(1 for d in in_degs if d == 0))
        metrics["avg_in_degree"] = round(
            sum(in_degs) / max(1, len(in_degs)), 2)

        # Graph depth = longest topo chain (DAG longest path).
        depth = [0] * len(arrows)
        for idx in order:
            max_parent = 0
            for parent in deps[idx]:
                if depth[parent] + 1 > max_parent:
                    max_parent = depth[parent] + 1
            depth[idx] = max_parent
        metrics["graph_depth"] = int(max(depth) + 1) if depth else 0

        # Weakly connected components: union-find on dep edges.
        parent = list(range(len(arrows)))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        for i in range(len(arrows)):
            for j in deps[i]:
                union(i, j)
        roots = {find(i) for i in range(len(arrows))}
        metrics["components"] = len(roots)

    # Save a debug image showing the computed order over the composite.
    try:
        from solve_oneshot import draw_debug
        dbg = draw_debug(composite, arrows, order, labels)
        cv2.imwrite("global_order_debug.png", dbg)
        print(f"[solve] wrote global_order_debug.png")
    except Exception as e:
        print(f"[solve] debug image failed: {e}")

    # Localize once at the start so we know our actual offset regardless of
    # where the map phase left us.
    sc = take_screenshot(controller, wt)
    loc, score = pm.localize_view(sc)
    if loc is not None and score > 0.05:
        cur_offset = loc
        print(f"[solve] initial localize: offset={loc} (score {score:.3f})")
    else:
        cur_offset = pm.current_offset
        print(f"[solve] initial localize failed (score {score:.3f}); "
              f"assuming offset={cur_offset}")

    # Per-tap mode: fresh ss + scan + tap per arrow. Slower than batch but
    # reliable. Verify+retry happens inline on the NEXT iteration's scan so
    # there's no extra cost beyond what we already do.
    margin = 100
    bottom_ui_band = 110
    last_tapped = None
    main_solve_t0 = time.time()
    consecutive_skips = 0
    for i, idx in enumerate(order):
        if stop_key_pressed('"'):
            print("killed")
            break
        # Bail out of planned order if we keep skipping - remaining work
        # will be handled by the cleanup / rescue passes, which scan the
        # visible view directly.
        if consecutive_skips >= 3:
            print(f"  [planned-order] {consecutive_skips} skips in a row at "
                  f"{i}/{len(order)} - abandoning planned order, falling "
                  f"through to cleanup/rescue")
            break
        a = arrows[idx]
        sc = take_screenshot(controller, wt)
        loc, score = pm.localize_view(sc)
        if loc is not None and score >= 0.20:
            cur_offset = loc
        h, w = sc.shape[:2]

        # Fast ROI scan around the previous tap location only - 1 direction,
        # small ROI. Used for verifying the previous tap.
        # Verify+retry mechanism disabled - it was generating false-positive
        # "still black" reports (transient animation pixels) and triggering
        # second taps that landed on adjacent arrows. The original single-
        # tap flow with visual confirm is more reliable.
        last_tapped = None

        # First, try to find the arrow from CURRENT position - even if it's
        # near the edge (no need to pan if we can already see it).
        sx = a["global_tip"][0] - cur_offset[0]
        sy = a["global_tip"][1] - cur_offset[1]
        match = None
        best_d = 1e9
        if 0 < sx < w and 0 < sy < h:
            hits = scanner.fast_find(sc, a["direction"], (sx, sy), radius=70)
            for la in hits:
                d = (la["tip"][0] - sx) ** 2 + (la["tip"][1] - sy) ** 2
                if d < best_d:
                    best_d = d
                    match = la

        # If no match nearby AND arrow is well outside the safe X zone, pan.
        # (Y is ignored - horizontal-only navigation while vertical map is
        # disabled.)
        need_pan = (match is None or best_d ** 0.5 > 60) and not (
            margin < sx < w - margin)
        if need_pan:
            print(f"  pan for {i+1}/{len(order)} "
                  f"(global ({a['global_tip'][0]:.0f},"
                  f"{a['global_tip'][1]:.0f}), cur {cur_offset})")
            cur_offset, visible = pan_until_visible(
                controller, wt, pm, a, cur_offset, w, args,
                margin=margin)
            metrics["pans"] += 1
            if not visible:
                print(f"    -> arrow {i+1} not visible, skipping")
                metrics["skips"] += 1
                consecutive_skips += 1
                continue
            sc = take_screenshot(controller, wt)
            loc, score = pm.localize_view(sc)
            if loc is not None and score >= 0.15:
                cur_offset = loc
            h, w = sc.shape[:2]

        # Final match (may have moved due to pan).
        esx = a["global_tip"][0] - cur_offset[0]
        esy = a["global_tip"][1] - cur_offset[1]
        if match is None or best_d ** 0.5 > 60:
            best_d = 1e9
            match = None
            hits = scanner.fast_find(sc, a["direction"], (esx, esy), radius=70)
            for la in hits:
                d = (la["tip"][0] - esx) ** 2 + (la["tip"][1] - esy) ** 2
                if d < best_d:
                    best_d = d
                    match = la
        if match is None or best_d ** 0.5 > 45:
            hits = scanner.fast_find(sc, a["direction"], (esx, esy),
                                     radius=180)
            for la in hits:
                d = (la["tip"][0] - esx) ** 2 + (la["tip"][1] - esy) ** 2
                if d < best_d:
                    best_d = d
                    match = la
        if match is None or best_d ** 0.5 > 120:
            print(f"  {i+1:>3}/{len(order)}  {a['direction']:<5} "
                  f"NO MATCH d={best_d**0.5:.0f}px; skip")
            metrics["skips"] += 1
            consecutive_skips += 1
            continue
        if match.get("color") == "blue":
            continue
        tap_x, tap_y = arrow_tap_position(
            match, sc, scanner.dark_threshold,
            offset_x_ratio=args.tap_offset_x,
            offset_y_ratio=args.tap_offset_y,
            offset_x_px=args.tap_offset_x_px,
            offset_y_px=args.tap_offset_y_px,
        )
        if tap_y > h - bottom_ui_band:
            tap_y = h - bottom_ui_band
        print(f"  {i+1:>3}/{len(order)}  {a['direction']:<5} "
              f"d={best_d**0.5:.0f}px tap=({tap_x},{tap_y})")
        controller.tap(tap_x, tap_y, hold_ms=args.tap_hold_ms)
        last_tapped = {
            "idx": i + 1,
            "direction": a["direction"],
            "global_tip": a["global_tip"],
        }
        consecutive_skips = 0  # progress - reset the skip counter
        time.sleep(args.inter_tap_delay)

    metrics["main_solve_time_s"] = round(time.time() - main_solve_t0, 2)
    cleanup_t0 = time.time()

    # ----- LEVEL-END DETECTION -----
    # Before cleanup, check if we're actually still on the puzzle. If the
    # level-select screen (with 'Seviye N' blue text) or the failure dialog
    # is up, skip cleanup entirely - scanner.scan on those screens would
    # find false-positive 'arrows' in UI icons (trophy silhouette, Arrows
    # logo's triangle, etc.) and tap them, hitting the Meydan Oku card.
    sc_end_check = take_screenshot(controller, wt)
    end_label, _, _ = detect_via_seviye(sc_end_check)
    if end_label is not None:
        print("[puzzle-end] Seviye text detected - puzzle already over, "
              "skipping cleanup pass")
    else:
        # Quick darkness sanity: if hardly any dark ink is on the visible
        # view, there's no puzzle left to clean up.
        gray_end = cv2.cvtColor(sc_end_check, cv2.COLOR_BGR2GRAY)
        dark_pct = float((gray_end < scanner.dark_threshold).mean())
        if dark_pct < 0.02:
            print(f"[puzzle-end] dark coverage {dark_pct:.3f} too low - "
                  f"puzzle already over, skipping cleanup")
            end_label = "blank"

    # ----- CLEANUP PASS -----
    # Start by panning all the way LEFT (using a fixed pan count so we don't
    # rely on edge_overflow which can mis-report at extremes). Then sweep
    # back to the right, solving every view as we go. Repeat until no view
    # contains a tappable black arrow.
    def solve_current_view():
        if stop_key_pressed('"'):
            return 0
        sc = take_screenshot(controller, wt)
        local = scanner.scan(sc)
        blacks = [la for la in local
                  if la.get("color", "black") == "black"]
        if not blacks:
            return 0
        labels = find_arrow_bodies(
            sc, blacks, scanner.dark_threshold,
            scanner.roi_top, scanner.roi_bottom_skip,
        )
        deps = build_dependency_graph(blacks, labels)
        local_order = topo_sort(deps, len(blacks))
        # Conservative: only tap an arrow whose forward path exits the view
        # through an edge that has NO off-screen overflow. If path goes
        # toward an edge with overflow there might be a blocker off-screen.
        e = edge_overflow(sc, scanner.dark_threshold,
                          scanner.roi_top, scanner.roi_bottom_skip)
        h_sc, w_sc = sc.shape[:2]

        def safe_to_tap(la):
            tip_x, tip_y = la["tip"]
            dx, dy = DIR_VECTOR[la["direction"]]
            x, y = float(tip_x), float(tip_y)
            for _ in range(3000):
                x += dx
                y += dy
                if x < 0:
                    return not e.get("left", False)
                if x >= w_sc:
                    return not e.get("right", False)
                if y < 0:
                    return not e.get("top", False)
                if y >= h_sc:
                    return not e.get("bottom", False)
            return True

        tapped = 0
        for li in local_order:
            if stop_key_pressed('"'):
                break
            la = blacks[li]
            if not safe_to_tap(la):
                continue  # path might be blocked off-screen
            tx, ty = arrow_tap_position(
                la, sc, scanner.dark_threshold,
                offset_x_ratio=args.tap_offset_x,
                offset_y_ratio=args.tap_offset_y,
                offset_x_px=args.tap_offset_x_px,
                offset_y_px=args.tap_offset_y_px,
            )
            if ty > h_sc - 110:
                ty = h_sc - 110
            controller.tap(tx, ty, hold_ms=args.tap_hold_ms)
            metrics["cleanup_taps"] += 1
            tapped += 1
            time.sleep(args.inter_tap_delay)
        return tapped

    # Vertical mapping disabled - always treat as a single horizontal row.
    n_y_rows = 1
    n_x_views = max(2, len(pm.views) + 2)
    if end_label is not None:
        # Puzzle already over (Seviye text on screen). Defer save to main()
        # which double-checks the menu before deciding success vs failure.
        metrics["cleanup_time_s"] = round(time.time() - cleanup_t0, 2)
        metrics["solve_time_s"] = round(time.time() - solve_t0, 2)
        metrics["result"] = "pending-success"
        return metrics
    print(f"[cleanup] starting visible-arrow pass - estimated {n_y_rows} "
          f"vertical row(s), {n_x_views} horizontal pans/row")

    for cleanup_round in range(1, 8):
        if stop_key_pressed('"'):
            print("killed")
            break
        # Pan all the way UP first (only meaningful if n_y_rows > 1).
        if n_y_rows > 1:
            for _ in range(n_y_rows + 2):
                if stop_key_pressed('"'):
                    break
                pan_screen(controller, "up", args.pan_distance,
                           duration_ms=args.pan_duration_ms, window_title=wt)
                time.sleep(0.30)
        round_tapped = 0
        # For each Y row, do a horizontal left-to-right sweep with solves.
        for row in range(n_y_rows):
            if stop_key_pressed('"'):
                break
            # Pan to left extreme.
            for _ in range(n_x_views):
                if stop_key_pressed('"'):
                    break
                pan_screen(controller, "left", args.pan_distance,
                           duration_ms=args.pan_duration_ms, window_title=wt)
                time.sleep(0.30)
            # Sweep right with solves.
            for _ in range(n_x_views + 1):
                if stop_key_pressed('"'):
                    break
                t = solve_current_view()
                round_tapped += t
                if t > 0:
                    time.sleep(0.20)
                pan_screen(controller, "right", args.pan_distance,
                           duration_ms=args.pan_duration_ms, window_title=wt)
                time.sleep(0.30)
            round_tapped += solve_current_view()
            # Move down to next row (unless last).
            if row < n_y_rows - 1:
                pan_screen(controller, "down", args.pan_distance,
                           duration_ms=args.pan_duration_ms, window_title=wt)
                time.sleep(0.30)
        print(f"[cleanup] round {cleanup_round}: {round_tapped} arrows tapped")
        if round_tapped == 0:
            break

    metrics["cleanup_time_s"] = round(time.time() - cleanup_t0, 2)
    metrics["solve_time_s"] = round(time.time() - solve_t0, 2)
    metrics["result"] = "pending-success"
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--inter-tap-delay", type=float, default=0.12)
    parser.add_argument("--tap-hold-ms", type=int, default=120)
    parser.add_argument("--tap-offset-x", type=float, default=0.0)
    parser.add_argument("--tap-offset-y", type=float, default=0.7)
    parser.add_argument("--tap-offset-x-px", type=int, default=0)
    parser.add_argument("--tap-offset-y-px", type=int, default=0)
    parser.add_argument("--pan-distance", type=float, default=0.32)
    parser.add_argument("--pan-duration-ms", type=int, default=550)
    parser.add_argument("--max-pan-passes", type=int, default=40)
    parser.add_argument("--max-map-steps", type=int, default=20)
    parser.add_argument("--skip-zoom", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    config["debug"] = True

    controller = Controller(config)
    if not controller.is_device_connected():
        print("adb not connected")
        return

    scanner = ArrowheadScanner(config)
    zoom = ZoomController(config, controller)
    wt = config.get("emulator_window_title", "LDPlayer")

    global _LAST_LEVEL_TEXT
    puzzle_num = 0

    def wait_for_puzzle_to_load(max_wait_s=15):
        """After tapping Oyna, wait until the big blue Oyna button disappears.

        Uses a simple HSV blob check - NO OCR, NO seviye text detection.
        The Oyna button is bright blue (H 105-130, S≥120, V≥120), large
        (area≥5000, width≥30% of screen).  Once it's gone the puzzle has loaded.
        """
        t = time.time()
        while time.time() - t < max_wait_s:
            if stop_key_pressed('"'):
                return False
            time.sleep(0.5)
            sc = take_screenshot(controller, wt)
            h_sc, w_sc = sc.shape[:2]
            hsv = cv2.cvtColor(sc, cv2.COLOR_BGR2HSV)
            # Strict bright-blue: catches Oyna button, NOT dark navy arrows.
            blue = cv2.inRange(hsv,
                               np.array([105, 120, 120]),
                               np.array([130, 255, 255]))
            blue[int(h_sc * 0.95):, :] = 0   # ignore bottom nav bar
            n, _, stats, cents = cv2.connectedComponentsWithStats(blue)
            oyna_present = False
            for i in range(1, n):
                bx, by, bw, bh, area = stats[i]
                if (area >= 5000 and bh >= 40 and bw >= w_sc * 0.30):
                    cx, cy = cents[i]
                    if cy > h_sc * 0.40:   # must be in lower half
                        oyna_present = True
                        break
            if not oyna_present:
                return True   # menu gone - puzzle is on screen
        return False

    # Tracks the start time of the current puzzle attempt so we can record
    # elapsed time even on failure. Wrapped in a list for closure mutation.
    _puzzle_start = [0.0]

    def handle_menu(sc):
        """If sc shows the menu/dialog, tap the right button and wait for
        the puzzle to load. Returns True if we were on a menu."""
        label, bx, by = detect_menu_button(sc)
        if label is None:
            return False
        print(f"[menu] '{label}' detected at ({bx},{by}) - tapping")

        # --- LEVEL TEXT CONSENSUS ---
        # Take multiple OCR reads of the menu and lock in the most common
        # valid result. This prevents a single noisy OCR pass (e.g. while
        # text is still fading in) from being saved as the level identity.
        global _LAST_LEVEL_TEXT
        if label != "yeniden_baslat":
            # Reset stale value — we want fresh reads for the NEW level,
            # not the level we just finished.
            _LAST_LEVEL_TEXT = None
            readings = []
            # Take 3 fresh reads.
            for _ in range(3):
                if stop_key_pressed('"'):
                    break
                time.sleep(0.35)
                rsc = take_screenshot(controller, wt)
                _LAST_LEVEL_TEXT = None
                detect_via_seviye(rsc)
                if _LAST_LEVEL_TEXT and re.search(r'[Ss]eviye\s*\d+',
                                                  _LAST_LEVEL_TEXT):
                    readings.append(_LAST_LEVEL_TEXT)
            if readings:
                from collections import Counter as _Counter
                best, votes = _Counter(readings).most_common(1)[0]
                _LAST_LEVEL_TEXT = best
                print(f"[LEVEL] consensus: '{best}' "
                      f"({votes}/{len(readings)} reads agree, "
                      f"all reads={readings})")
            elif _LAST_LEVEL_TEXT is None:
                ocr_level_text_from_menu(sc)

        # --- FAIL HANDLING ---
        # If the failure dialog appeared (Yeniden Başlat), record the level
        # as failed BEFORE tapping it. puzzle_num already counted this attempt.
        if label == "yeniden_baslat":
            elapsed = (time.time() - _puzzle_start[0]
                       if _puzzle_start[0] else 0.0)
            fail_m = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "puzzle_num": puzzle_num,
                "level_text": _LAST_LEVEL_TEXT,
                "result": "failed",
                "solve_time_s": round(elapsed, 2),
                "map_time_s": 0.0,
                "main_solve_time_s": 0.0,
                "cleanup_time_s": 0.0,
            }
            print("[fail] Yeniden Başlat detected - saving result=failed")
            save_level_metrics(fail_m)

        controller.tap(bx, by, hold_ms=args.tap_hold_ms)
        time.sleep(1.5)
        if wait_for_puzzle_to_load():
            print("[menu] puzzle loaded")
        else:
            print("[menu] puzzle did not appear after click - retrying loop")
        return True

    while True:
        if stop_key_pressed('"'):
            print("killed")
            return

        # 1) Check whether we're on a menu screen (after a previous
        # solve, after a failed level, or right at script startup).
        sc = take_screenshot(controller, wt)
        puzzle_scene = is_puzzle_scene(sc)
        if puzzle_scene is True:
            pass  # definitively in puzzle - go solve
        elif handle_menu(sc):
            # Menu detected and handled - restart from top to verify.
            continue
        else:
            # No menu found AND puzzle UI also not confirmed (templates
            # missing or no match). Could be a transitional screen. If
            # templates ARE installed and they don't see the puzzle UI,
            # be cautious - wait briefly and retry.
            if puzzle_scene is False:
                print("[transition] no menu and no puzzle UI - waiting 1.5s")
                time.sleep(1.5)
                continue

        # 2) Verify we're actually inside a puzzle. Templates (back/undo)
        # are the strongest signal: if they're visible, we're in a puzzle
        # regardless of arrow count - could be 1 arrow left to clean up.
        # Without templates, fall back to dark-coverage + arrow-count heuristic.
        gray_check = cv2.cvtColor(sc, cv2.COLOR_BGR2GRAY)
        dark_pct = float((gray_check < scanner.dark_threshold).mean())
        if puzzle_scene is True:
            # Templates confirm we're in a puzzle - proceed even with 1
            # arrow remaining.
            pass
        elif dark_pct < 0.008:
            MIN_REAL_ARROWS = 6
            quick_scan = scanner.scan(sc)
            n_found = len(quick_scan)
            if n_found < MIN_REAL_ARROWS:
                print(f"[wait] looks like transition (dark={dark_pct:.3f}, "
                      f"only {n_found} arrows, no puzzle UI template "
                      f"match) - waiting 1.5s")
                time.sleep(1.5)
                continue
            else:
                print(f"[wait] low dark coverage but scanner found "
                      f"{n_found} arrows - proceeding")

        # 3) Now solve.
        puzzle_num += 1
        _puzzle_start[0] = time.time()
        lvl = _LAST_LEVEL_TEXT or "?"
        print(f"\n========== puzzle #{puzzle_num} (level: {lvl}) ==========")
        if not args.skip_zoom:
            print("zoom out")
            zoom.zoom_out()
            time.sleep(0.4)
        t0 = time.time()
        pm = map_puzzle(controller, scanner, args, wt)
        if pm is None:
            return
        map_dur = time.time() - t0
        print(f"map phase done in {map_dur:.1f}s")
        solve_metrics = solve_with_map(controller, scanner, args, pm, wt,
                                       puzzle_num=puzzle_num,
                                       map_time_s=map_dur)
        print(f"\npuzzle #{puzzle_num} total {time.time() - t0:.1f}s")

        # -- FAIL-SAFE OUTCOME DETECTION --
        # Tier 1: wait ~5 s for menu (Seviye text) or fail dialog.
        # Tier 2: if neither, run a rescue cleanup sweep (left→right scan +
        #          tap any remaining black arrows). Maybe we declared
        #          'puzzle over' prematurely.
        # Tier 3: if still nothing after another ~5 s, STOP the program.
        if solve_metrics is None:
            print("[metrics] solver returned nothing - not saving")
            continue

        def _check_outcome(seconds):
            """Returns 'success', 'fail', 'still_in_puzzle', 'killed' or
            None within `seconds`. Order of checks matters:
              1. Puzzle UI visible → still_in_puzzle (hard veto)
              2. Menu signals (template, Seviye text) → success
              3. Yeniden Başlat dialog → fail
              4. Blank screen + known level → success
            Arrow count is NOT used to block success - the menu screen has
            UI elements (Arrows logo's triangle, etc.) that get scanned as
            false-positive arrows.
            """
            deadline = time.time() + seconds
            while time.time() < deadline:
                if stop_key_pressed('"'):
                    return "killed"
                sc_c = take_screenshot(controller, wt)
                # 1. HARD VETO - puzzle UI present.
                if is_puzzle_scene(sc_c) is True:
                    print("[outcome] back/undo icons still visible - "
                          "puzzle NOT finished, will re-solve")
                    return "still_in_puzzle"
                # 2. POSITIVE MENU SIGNALS.
                if is_menu_scene(sc_c) is True:
                    print("[outcome] menu template matched - success")
                    return "success"
                if detect_via_seviye(sc_c)[0] is not None:
                    print("[outcome] Seviye text detected - success")
                    return "success"
                # 3. FAIL DIALOG.
                lab2, _, _ = detect_menu_button(sc_c)
                if lab2 == "yeniden_baslat":
                    return "fail"
                # 4. BLANK SCREEN FALLBACK.
                gray = cv2.cvtColor(sc_c, cv2.COLOR_BGR2GRAY)
                dark_pct = float((gray < scanner.dark_threshold).mean())
                if dark_pct < 0.006 and _LAST_LEVEL_TEXT:
                    print(f"[outcome] blank screen (dark={dark_pct:.4f}) "
                          f"after solve - treating as success")
                    return "success"
                time.sleep(0.8)
            return None

        outcome = _check_outcome(5.0)
        if outcome is None:
            # Tier 2: adaptive rescue. Each round: scan → solve visible
            # black arrows → if nothing solvable here, pan toward the
            # edge that still has off-screen content. Stop when neither
            # arrows nor overflow remain.
            print("[fail-safe] menu didn't appear in 5s - adaptive rescue")
            rescue_no_progress = 0
            for rescue_round in range(1, 25):
                if stop_key_pressed('"'):
                    break
                rsc = take_screenshot(controller, wt)
                # MENU GUARD - if menu signals visible, we're done; the
                # earlier outcome detection just missed it. Bail before
                # tapping UI fragments as fake arrows.
                if (is_menu_scene(rsc) is True
                        or detect_via_seviye(rsc)[0] is not None):
                    print(f"[rescue] round {rescue_round}: menu visible, "
                          f"stopping rescue")
                    break
                local = scanner.scan(rsc)
                blacks = [la for la in local
                          if la.get("color", "black") == "black"]
                e = edge_overflow(rsc, scanner.dark_threshold,
                                  scanner.roi_top, scanner.roi_bottom_skip)
                # If nothing visible and no off-screen content → done.
                if not blacks and not e.get("left") and not e.get("right"):
                    print(f"[rescue] round {rescue_round}: clean view, "
                          f"stopping rescue")
                    break
                tapped_this_round = 0
                if blacks:
                    labels = find_arrow_bodies(
                        rsc, blacks, scanner.dark_threshold,
                        scanner.roi_top, scanner.roi_bottom_skip,
                    )
                    deps = build_dependency_graph(blacks, labels)
                    order_r = topo_sort(deps, len(blacks))
                    h_rsc, w_rsc = rsc.shape[:2]

                    def _safe_in_view(la):
                        tip_x, tip_y = la["tip"]
                        dx, dy = DIR_VECTOR[la["direction"]]
                        x, y = float(tip_x), float(tip_y)
                        for _ in range(3000):
                            x += dx; y += dy
                            if x < 0:   return not e.get("left", False)
                            if x >= w_rsc: return not e.get("right", False)
                            if y < 0:   return not e.get("top", False)
                            if y >= h_rsc: return not e.get("bottom", False)
                        return True

                    for ri in order_r:
                        if stop_key_pressed('"'):
                            break
                        la = blacks[ri]
                        if not _safe_in_view(la):
                            continue
                        tx, ty = arrow_tap_position(
                            la, rsc, scanner.dark_threshold,
                            offset_x_ratio=args.tap_offset_x,
                            offset_y_ratio=args.tap_offset_y,
                            offset_x_px=args.tap_offset_x_px,
                            offset_y_px=args.tap_offset_y_px,
                        )
                        if ty > h_rsc - 110:
                            ty = h_rsc - 110
                        controller.tap(tx, ty, hold_ms=args.tap_hold_ms)
                        tapped_this_round += 1
                        time.sleep(0.05)
                    if tapped_this_round > 0:
                        print(f"[rescue] round {rescue_round}: tapped "
                              f"{tapped_this_round} arrow(s)")
                        time.sleep(0.5)  # let animations settle
                        rescue_no_progress = 0
                        continue
                # Nothing tappable here - pan toward overflow side.
                if e.get("left"):
                    pan_screen(controller, "left", args.pan_distance,
                               duration_ms=args.pan_duration_ms,
                               window_title=wt)
                    print(f"[rescue] round {rescue_round}: pan left")
                    time.sleep(0.35)
                    rescue_no_progress = 0
                elif e.get("right"):
                    pan_screen(controller, "right", args.pan_distance,
                               duration_ms=args.pan_duration_ms,
                               window_title=wt)
                    print(f"[rescue] round {rescue_round}: pan right")
                    time.sleep(0.35)
                    rescue_no_progress = 0
                else:
                    rescue_no_progress += 1
                    if rescue_no_progress >= 2:
                        print(f"[rescue] round {rescue_round}: stuck, "
                              f"giving up rescue")
                        break
            outcome = _check_outcome(5.0)

        if outcome == "still_in_puzzle":
            # Tight manual rescue: don't re-zoom/re-map. Just scan + solve
            # the current view, then pan alternating directions to find any
            # remaining arrows, until puzzle UI disappears.
            print("[outcome] puzzle still in progress - manual rescue loop")
            pan_dirs = ["right", "left", "right", "left", "left", "right"]
            pan_idx = 0
            no_progress_rounds = 0
            for r_round in range(40):
                if stop_key_pressed('"'):
                    break
                r_sc = take_screenshot(controller, wt)
                # Done? Puzzle UI gone means we reached the menu.
                if is_puzzle_scene(r_sc) is not True:
                    print(f"[manual-rescue] back/undo gone after "
                          f"{r_round} rounds - puzzle done")
                    break
                # Solve visible blacks with safe-to-tap filter.
                r_local = scanner.scan(r_sc)
                r_blacks = [a for a in r_local
                            if a.get("color", "black") == "black"]
                r_e = edge_overflow(
                    r_sc, scanner.dark_threshold,
                    scanner.roi_top, scanner.roi_bottom_skip)
                r_h, r_w = r_sc.shape[:2]

                def _safe(la):
                    tx, ty = la["tip"]
                    dx, dy = DIR_VECTOR[la["direction"]]
                    x, y = float(tx), float(ty)
                    for _ in range(3000):
                        x += dx; y += dy
                        if x < 0:    return not r_e.get("left", False)
                        if x >= r_w: return not r_e.get("right", False)
                        if y < 0:    return not r_e.get("top", False)
                        if y >= r_h: return not r_e.get("bottom", False)
                    return True

                tapped_here = 0
                if r_blacks:
                    r_labels = find_arrow_bodies(
                        r_sc, r_blacks, scanner.dark_threshold,
                        scanner.roi_top, scanner.roi_bottom_skip)
                    r_deps = build_dependency_graph(r_blacks, r_labels)
                    r_order = topo_sort(r_deps, len(r_blacks))
                    for ri in r_order:
                        if stop_key_pressed('"'):
                            break
                        la = r_blacks[ri]
                        if not _safe(la):
                            continue
                        tx, ty = arrow_tap_position(
                            la, r_sc, scanner.dark_threshold,
                            offset_x_ratio=args.tap_offset_x,
                            offset_y_ratio=args.tap_offset_y,
                            offset_x_px=args.tap_offset_x_px,
                            offset_y_px=args.tap_offset_y_px,
                        )
                        if ty > r_h - 110:
                            ty = r_h - 110
                        controller.tap(tx, ty, hold_ms=args.tap_hold_ms)
                        tapped_here += 1
                        time.sleep(0.05)
                    if tapped_here:
                        print(f"[manual-rescue] round {r_round}: tapped "
                              f"{tapped_here} arrow(s)")
                        no_progress_rounds = 0
                        time.sleep(0.4)
                        continue
                # No safe tap available - pan to look around.
                direction = pan_dirs[pan_idx % len(pan_dirs)]
                pan_idx += 1
                pan_screen(controller, direction, args.pan_distance,
                           duration_ms=args.pan_duration_ms,
                           window_title=wt)
                print(f"[manual-rescue] round {r_round}: pan {direction}")
                time.sleep(0.4)
                no_progress_rounds += 1
                if no_progress_rounds >= 8:
                    print(f"[manual-rescue] no progress for 8 pans, "
                          f"giving up; will fall through")
                    break
            # -- end of manual-rescue for loop --

        # -- FINAL OUTCOME + SAVE --------------------------------------------
        if outcome == "killed":
            print("killed")
            return

        if outcome == "still_in_puzzle":
            # Manual rescue ran but puzzle UI still present - do one last
            # outcome check before giving up.
            outcome = _check_outcome(3.0)

        if solve_metrics is not None:
            if outcome == "fail":
                solve_metrics["result"] = "failed"
                # Also save the failure screenshot for debugging.
                if _puzzle_start[0]:
                    solve_metrics["solve_time_s"] = round(
                        time.time() - _puzzle_start[0], 2)
            else:
                solve_metrics["result"] = "success"
            save_level_metrics(solve_metrics)

        if outcome == "killed":
            return

        # -- TRANSITION WAIT -------------------------------------------------
        # Wait until the Oyna button is STABLE (visible 2 checks in a row)
        # before continuing -- behaves like a fresh restart each time.
        # Minimum 2s, maximum 12s.
        _LAST_LEVEL_TEXT = None          # hard reset before new level
        print("[transition] waiting for stable menu...")
        stable = 0
        t_trans = time.time()
        while time.time() - t_trans < 12.0:
            if stop_key_pressed('"'):
                print("killed")
                return
            time.sleep(0.5)
            # minimum 2s blind wait first
            if time.time() - t_trans < 2.0:
                continue
            sc_t = take_screenshot(controller, wt)
            lab_t, _, _ = detect_menu_button(sc_t)
            if lab_t in ("seviye_oyna", "oyna_or_blue_button"):
                stable += 1
                if stable >= 2:   # stable for 1s → menu fully loaded
                    print(f"[transition] menu stable after "
                          f"{time.time()-t_trans:.1f}s")
                    break
            else:
                stable = 0
        # -- end of while True iteration --------------------------------------


if __name__ == "__main__":
    main()
