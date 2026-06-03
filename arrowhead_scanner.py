"""
Arrowhead-based scanner for the Arrows game.

Each arrow is detected by its triangular head only (the shafts are ignored).
For each detected arrow:
  - position  = screen pixel of the arrowhead tip
  - direction = UP / DOWN / LEFT / RIGHT
  - blocked   = True if any dark pixels lie on the straight line from the
                arrowhead to the screen edge in its pointing direction

This does not require a grid: tapping happens at the arrowhead's screen
position, and "legal move" is decided by pixel-level path clarity.
"""
import os

import cv2
import numpy as np


DIRECTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
TEMPLATE_FILES = {
    "UP": "arrow_up.png",
    "DOWN": "arrow_down.png",
    "LEFT": "arrow_left.png",
    "RIGHT": "arrow_right.png",
}

# Where the "tip" of the arrowhead is, relative to the template bounding box.
# Each template is a small triangle. The tip is at the pointed end.
TIP_OFFSETS = {
    "UP":    (0.5, 0.0),
    "DOWN":  (0.5, 1.0),
    "LEFT":  (0.0, 0.5),
    "RIGHT": (1.0, 0.5),
}

# Unit vector in the pointing direction.
DIR_VECTOR = {
    "UP":    (0, -1),
    "DOWN":  (0, 1),
    "LEFT":  (-1, 0),
    "RIGHT": (1, 0),
}


class ArrowheadScanner:
    def __init__(self, config):
        self.templates_dir = config.get("templates_dir", "templates/arrows")
        self.threshold = float(config.get("arrow_match_threshold", 0.74))
        # Color classification (BGR thresholds, since OpenCV reads BGR).
        # An arrow is RED if R is much higher than B and G.
        # An arrow is BLUE if B is much higher than R (saturated blue).
        # Otherwise treated as BLACK/normal (dark navy etc.).
        self.color_red_margin = int(config.get("color_red_margin", 40))
        self.color_blue_margin = int(config.get("color_blue_margin", 40))
        self.color_max_dark = int(config.get("color_max_dark", 130))
        self.nms_iou = float(config.get("nms_iou", 0.25))
        self.dark_threshold = int(config.get("dark_threshold", 150))
        self.path_step_pixels = int(config.get("path_step_pixels", 3))
        self.path_clearance_after_head = int(config.get("path_clearance_after_head", 6))
        self.scales = config.get(
            "arrow_template_scales",
            [0.55, 0.70, 0.85, 1.0, 1.15, 1.3, 1.5]
        )
        # Region of interest: ignore top header and bottom nav.
        self.roi_top = int(config.get("roi_top", 130))
        self.roi_bottom_skip = int(config.get("roi_bottom_skip", 110))
        # Forward brightness check at tip. A real arrowhead has bright (or
        # mostly bright) pixels in its forward direction; a shaft bend is
        # surrounded by dark in all directions. We use a permissive ratio so
        # arrows blocked by a NEAR neighbor are still accepted.
        self.tip_lookahead = int(config.get("tip_lookahead", 7))
        self.tip_min_bright_ratio = float(config.get("tip_min_bright_ratio", 0.25))
        self.debug = bool(config.get("debug", False))
        self.debug_dir = config.get("debug_dir", "debug")
        self.templates = self._load_templates()
        if self.debug:
            os.makedirs(self.debug_dir, exist_ok=True)

    def _load_templates(self):
        loaded = {}
        for direction, fname in TEMPLATE_FILES.items():
            path = os.path.join(self.templates_dir, fname)
            if not os.path.exists(path):
                print(f"[Scanner] template missing: {path}")
                continue
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"[Scanner] could not read: {path}")
                continue
            loaded[direction] = img
            print(f"[Scanner] loaded {direction}: {img.shape[1]}x{img.shape[0]} (gray)")
        return loaded

    def _match_one_direction(self, screenshot, direction, tmpl):
        # Convert screenshot to grayscale once (templates are already gray).
        # Grayscale matching is color-blind, so red/blue/black arrows all match.
        if screenshot.ndim == 3:
            screenshot = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        boxes = []
        base_h, base_w = tmpl.shape[:2]
        sh, sw = screenshot.shape[:2]
        for scale in self.scales:
            tw = max(6, int(round(base_w * scale)))
            th = max(6, int(round(base_h * scale)))
            if tw >= sw or th >= sh:
                continue
            scaled = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(screenshot, scaled, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= self.threshold)
            for x, y in zip(xs.tolist(), ys.tolist()):
                score = float(res[y, x])
                boxes.append({
                    "x": int(x), "y": int(y),
                    "w": int(tw), "h": int(th),
                    "score": score,
                    "direction": direction,
                    "scale": scale,
                })
        return boxes

    @staticmethod
    def _iou(a, b):
        ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
        bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]
        ix1, iy1 = max(a["x"], b["x"]), max(a["y"], b["y"])
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        ua = a["w"] * a["h"] + b["w"] * b["h"] - inter
        return inter / ua

    def _nms(self, boxes):
        boxes = sorted(boxes, key=lambda b: b["score"], reverse=True)
        kept = []
        for b in boxes:
            if all(self._iou(b, k) < self.nms_iou for k in kept):
                kept.append(b)
        return kept

    def _filter_real_tips(self, gray, arrows):
        """Drop only obvious shaft-bend false positives.
        A real arrowhead has at least SOME background visible just ahead of
        the tip. A bend has dark on all sides. We reject only when nearly
        every forward sample is dark (bend) but keep blocked arrows where
        a few forward samples are bright."""
        if self.tip_min_bright_ratio <= 0:
            return arrows
        h, w = gray.shape
        kept = []
        for a in arrows:
            tip_x, tip_y = a["tip"]
            dx, dy = DIR_VECTOR[a["direction"]]
            bright = 0
            samples = 0
            for d in range(2, self.tip_lookahead + 2):
                fx = int(round(tip_x + dx * d))
                fy = int(round(tip_y + dy * d))
                if 0 <= fx < w and 0 <= fy < h:
                    if gray[fy, fx] >= self.dark_threshold:
                        bright += 1
                    samples += 1
            if samples == 0:
                kept.append(a)
                continue
            bright_ratio = bright / samples
            if bright_ratio >= self.tip_min_bright_ratio:
                a["fwd_bright_ratio"] = round(bright_ratio, 2)
                kept.append(a)
        return kept

    def detect_arrowheads(self, screenshot):
        # Crop to puzzle area once (faster than matching the full screen).
        sh, sw = screenshot.shape[:2]
        roi_top = max(0, min(self.roi_top, sh))
        roi_bottom = max(roi_top + 1, sh - max(0, self.roi_bottom_skip))
        crop = screenshot[roi_top:roi_bottom, :]
        all_boxes = []
        for direction, tmpl in self.templates.items():
            for b in self._match_one_direction(crop, direction, tmpl):
                b["y"] += roi_top  # map back to full-screen coords
                all_boxes.append(b)
        kept = self._nms(all_boxes)

        arrows = []
        for b in kept:
            tx_rel, ty_rel = TIP_OFFSETS[b["direction"]]
            tip_x = b["x"] + b["w"] * tx_rel
            tip_y = b["y"] + b["h"] * ty_rel
            arrows.append({
                "direction": b["direction"],
                "score": b["score"],
                "bbox": [b["x"], b["y"], b["w"], b["h"]],
                "tip": [float(tip_x), float(tip_y)],
            })

        # Drop bend-corner false positives.
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        arrows = self._filter_real_tips(gray, arrows)
        return arrows

    def _classify_color(self, screenshot, x, y, w, h):
        """Sample mean BGR inside the bbox and classify as black/red/blue."""
        x = max(0, int(x)); y = max(0, int(y))
        x2 = min(screenshot.shape[1], int(x + w))
        y2 = min(screenshot.shape[0], int(y + h))
        if x2 <= x or y2 <= y:
            return "unknown"
        patch = screenshot[y:y2, x:x2]
        # Look at darker pixels only (the arrow ink); ignore background.
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        mask = gray < 180
        if mask.sum() < 5:
            return "unknown"
        ink = patch[mask]
        b = float(ink[:, 0].mean())
        g = float(ink[:, 1].mean())
        r = float(ink[:, 2].mean())
        if r > b + self.color_red_margin and r > g + self.color_red_margin:
            return "red"
        if b > r + self.color_blue_margin and b > g - 10:
            # Solved arrows are a brighter/lighter blue than the regular dark navy.
            # Require the blue channel to be reasonably bright.
            if b > 140:
                return "blue"
        return "black"

    def _build_blocker_mask(self, screenshot, arrows):
        """Treat regular (black) + red arrows as blockers; ignore blue ones
        (they are removed). Default: all dark pixels are blockers, then we
        carve out the bboxes of blue arrows."""
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        dark = (gray < self.dark_threshold)
        for a in arrows:
            if a.get("color") == "blue":
                x, y, w, h = a["bbox"]
                pad = 4
                x1 = max(0, x - pad); y1 = max(0, y - pad)
                x2 = min(dark.shape[1], x + w + pad)
                y2 = min(dark.shape[0], y + h + pad)
                dark[y1:y2, x1:x2] = False
        return dark

    def _puzzle_extends_off_screen(self, screenshot):
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        dark = gray < self.dark_threshold
        h, w = dark.shape
        top = max(0, self.roi_top)
        bot = max(top + 1, h - self.roi_bottom_skip)
        band = 8
        min_pix = 8
        return {
            "left": int(dark[top:bot, :band].sum()) >= min_pix,
            "right": int(dark[top:bot, -band:].sum()) >= min_pix,
            "top": int(dark[top:top + band, :].sum()) >= min_pix,
            "bottom": int(dark[bot - band:bot, :].sum()) >= min_pix,
        }

    def _edge_band_dark(self, screenshot, side, near_y=None, near_x=None,
                       band=8, half_window=20):
        """Check if the screen edge has dark pixels near a specific row/col.
        For LEFT/RIGHT exits: focus around `near_y`. For TOP/BOTTOM: around
        `near_x`. Returns True if dark pixels found in that narrow band."""
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        dark = gray < self.dark_threshold
        h, w = dark.shape
        if side in ("left", "right"):
            if near_y is None:
                y1, y2 = self.roi_top, h - self.roi_bottom_skip
            else:
                y1 = max(self.roi_top, int(near_y) - half_window)
                y2 = min(h - self.roi_bottom_skip, int(near_y) + half_window)
            if y2 <= y1:
                return False
            strip = dark[y1:y2, :band] if side == "left" else dark[y1:y2, -band:]
        else:
            if near_x is None:
                x1, x2 = 0, w
            else:
                x1 = max(0, int(near_x) - half_window)
                x2 = min(w, int(near_x) + half_window)
            if x2 <= x1:
                return False
            if side == "top":
                strip = dark[self.roi_top:self.roi_top + band, x1:x2]
            else:
                bot = h - self.roi_bottom_skip
                strip = dark[bot - band:bot, x1:x2]
        return int(strip.sum()) >= 6

    def annotate_blocked(self, screenshot, arrows):
        for a in arrows:
            x, y, w, h = a["bbox"]
            a["color"] = self._classify_color(screenshot, x, y, w, h)
        dark = self._build_blocker_mask(screenshot, arrows)
        h, w = dark.shape
        top_exit = self.roi_top
        bottom_exit = h - self.roi_bottom_skip
        exit_side = {"UP": "top", "DOWN": "bottom",
                     "LEFT": "left", "RIGHT": "right"}
        for a in arrows:
            tip_x, tip_y = a["tip"]
            dx, dy = DIR_VECTOR[a["direction"]]
            start_x = int(round(tip_x + dx * self.path_clearance_after_head))
            start_y = int(round(tip_y + dy * self.path_clearance_after_head))
            blocked = False
            blocker_at = None
            x_, y_ = start_x, start_y
            step = self.path_step_pixels
            while 0 <= x_ < w and 0 <= y_ < h:
                if y_ < top_exit or y_ >= bottom_exit:
                    break
                if dark[y_, x_]:
                    blocked = True
                    blocker_at = (int(x_), int(y_))
                    break
                x_ += dx * step
                y_ += dy * step
            if not blocked:
                # Path exited the visible scan area. For LEFT/RIGHT arrows,
                # only mark off-screen unknown if there is dark content at the
                # SAME Y level on that side (not the entire edge). For UP/DOWN,
                # check around the arrow's X.
                side = exit_side[a["direction"]]
                if side in ("left", "right"):
                    near_y = a["tip"][1]
                    if self._edge_band_dark(screenshot, side, near_y=near_y):
                        a["off_screen_unknown"] = True
                else:
                    near_x = a["tip"][0]
                    if self._edge_band_dark(screenshot, side, near_x=near_x):
                        a["off_screen_unknown"] = True
            a["blocked"] = blocked
            a["off_screen_unknown"] = a.get("off_screen_unknown", False)
            if blocker_at is not None:
                a["blocker_at"] = blocker_at
        return arrows

    def scan(self, screenshot):
        arrows = self.detect_arrowheads(screenshot)
        arrows = self.annotate_blocked(screenshot, arrows)
        if self.debug:
            self._save_debug(screenshot, arrows)
        return arrows

    def fast_find(self, screenshot, direction, expected_xy, radius=70):
        """Fast one-direction, ROI-limited scan: matches only `direction`'s
        templates inside a (2*radius)x(2*radius) box around expected_xy.
        Returns a list of arrow dicts (tip in full-screen coords). Used for
        live visual-confirm where we already know what we're looking for."""
        if direction not in self.templates:
            return []
        tmpl = self.templates[direction]
        sh, sw = screenshot.shape[:2]
        ex, ey = int(expected_xy[0]), int(expected_xy[1])
        x0 = max(0, ex - radius)
        y0 = max(0, ey - radius)
        x1 = min(sw, ex + radius)
        y1 = min(sh, ey + radius)
        if x1 <= x0 or y1 <= y0:
            return []
        crop = screenshot[y0:y1, x0:x1]
        boxes = self._match_one_direction(crop, direction, tmpl)
        kept = self._nms(boxes)
        arrows = []
        for b in kept:
            tx_rel, ty_rel = TIP_OFFSETS[b["direction"]]
            tip_x = b["x"] + b["w"] * tx_rel + x0
            tip_y = b["y"] + b["h"] * ty_rel + y0
            bx, by, bw, bh = b["x"] + x0, b["y"] + y0, b["w"], b["h"]
            bbox = [bx, by, bw, bh]
            color = self._classify_color(screenshot, bx, by, bw, bh)
            arrows.append({
                "direction": b["direction"],
                "score": b["score"],
                "tip": (float(tip_x), float(tip_y)),
                "bbox": bbox,
                "color": color,
            })
        return arrows

    def draw_overlay(self, screenshot, arrows):
        overlay = screenshot.copy()
        for a in arrows:
            x, y, w, h = a["bbox"]
            col = a.get("color", "black")
            if col == "blue":
                color = (255, 200, 80)
            elif col == "red":
                color = (60, 60, 220)
            elif a.get("off_screen_unknown"):
                color = (0, 200, 255)   # yellow = waiting for pan
            elif not a["blocked"]:
                color = (0, 220, 0)
            else:
                color = (40, 40, 220)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
            tip = (int(a["tip"][0]), int(a["tip"][1]))
            cv2.circle(overlay, tip, 3, color, -1)
            dx, dy = DIR_VECTOR[a["direction"]]
            end = (tip[0] + dx * 40, tip[1] + dy * 40)
            cv2.line(overlay, tip, end, color, 2)
            tag = "?" if a.get("off_screen_unknown") else ('B' if a["blocked"] else 'C')
            label = f"{a['direction'][0]}{tag}"
            cv2.putText(overlay, label, (x, max(0, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        return overlay

    def _save_debug(self, screenshot, arrows):
        overlay = self.draw_overlay(screenshot, arrows)
        cv2.imwrite(os.path.join(self.debug_dir, "arrowhead_overlay.png"), overlay)
