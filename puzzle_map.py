"""
Global puzzle mapper. Pans through the entire puzzle, taking screenshots
at each position, and uses image registration to compute the actual pan
distance. Maintains a global dark mask and a global arrow list.
"""
import cv2
import numpy as np

from arrowhead_scanner import DIR_VECTOR


class PuzzleMap:
    def __init__(self):
        self.views = []  # list of dicts: offset (gx, gy), screenshot, dark_mask
        self.arrows_global = []  # list of arrow dicts with global coords
        self.current_offset = (0, 0)

    def add_view(self, screenshot, arrows_local, dark_threshold=150):
        """Register a view, computing its global offset via phase correlation
        against the previous view, then add arrows with global coords."""
        if not self.views:
            gx, gy = 0, 0
        else:
            prev = self.views[-1]
            shift = self._compute_shift(prev["screenshot"], screenshot)
            gx = prev["offset"][0] + shift[0]
            gy = prev["offset"][1] + shift[1]
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        dark = (gray < dark_threshold).astype(np.uint8)
        self.views.append({
            "offset": (gx, gy),
            "screenshot": screenshot,
            "dark": dark,
        })
        self.current_offset = (gx, gy)
        for a in arrows_local:
            ga = dict(a)
            ga["global_tip"] = (float(a["tip"][0] + gx),
                                float(a["tip"][1] + gy))
            x, y, w, h = a["bbox"]
            ga["global_bbox"] = [int(x + gx), int(y + gy), int(w), int(h)]
            ga["seen_at_offset"] = (gx, gy)
            self.arrows_global.append(ga)
        self.arrows_global = self._dedupe(self.arrows_global)

    def _compute_shift(self, prev, cur):
        prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cur_g = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
        shift, _ = cv2.phaseCorrelate(prev_g, cur_g)
        # phaseCorrelate returns (dx, dy) such that cur ~= shifted(prev, dx, dy).
        # If content moved right by N pixels between prev and cur, dx ~ +N.
        # We want global offset of cur w.r.t. prev: cur is shifted by -dx?
        # In practice this gives us how the FRAME shifted relative to the
        # content. We want the content's apparent shift.
        return (int(round(-shift[0])), int(round(-shift[1])))

    def _dedupe(self, arrows, tol=20):
        kept = []
        for a in arrows:
            gx, gy = a["global_tip"]
            d = a["direction"]
            close = False
            for k in kept:
                kx, ky = k["global_tip"]
                if k["direction"] == d and abs(kx - gx) < tol and abs(ky - gy) < tol:
                    close = True
                    if a.get("score", 0) > k.get("score", 0):
                        k.update(a)
                    break
            if not close:
                kept.append(a)
        return kept

    def stitched_dark_mask(self, padding=20):
        """Return (mask, origin) where origin is the global coordinate of the
        mask's [0,0] pixel. Used for global path checking."""
        if not self.views:
            return None, (0, 0)
        min_x = min(v["offset"][0] for v in self.views) - padding
        min_y = min(v["offset"][1] for v in self.views) - padding
        max_x = max(v["offset"][0] + v["dark"].shape[1]
                    for v in self.views) + padding
        max_y = max(v["offset"][1] + v["dark"].shape[0]
                    for v in self.views) + padding
        gw = max_x - min_x
        gh = max_y - min_y
        mask = np.zeros((gh, gw), dtype=np.uint8)
        for v in self.views:
            gx, gy = v["offset"]
            x = gx - min_x
            y = gy - min_y
            h, w = v["dark"].shape
            mask[y:y + h, x:x + w] = np.maximum(mask[y:y + h, x:x + w], v["dark"])
        return mask, (min_x, min_y)

    def stitched_screenshot(self, padding=20):
        """Return (composite_bgr, origin) — RGB stitched image aligned with
        the same coordinate system as stitched_dark_mask. Pixels not covered
        by any view default to white (typical game background)."""
        if not self.views:
            return None, (0, 0)
        min_x = min(v["offset"][0] for v in self.views) - padding
        min_y = min(v["offset"][1] for v in self.views) - padding
        max_x = max(v["offset"][0] + v["screenshot"].shape[1]
                    for v in self.views) + padding
        max_y = max(v["offset"][1] + v["screenshot"].shape[0]
                    for v in self.views) + padding
        gw = max_x - min_x
        gh = max_y - min_y
        composite = np.full((gh, gw, 3), 255, dtype=np.uint8)
        for v in self.views:
            gx, gy = v["offset"]
            x = gx - min_x
            y = gy - min_y
            h, w = v["screenshot"].shape[:2]
            composite[y:y + h, x:x + w] = v["screenshot"]
        return composite, (min_x, min_y)

    def global_path_status(self, arrow, mask, origin, roi_top, roi_bottom_skip,
                           clearance=6, step=2, max_steps=4000):
        """For an arrow at global coords, check if its forward path is clear
        based on the stitched global dark mask. Returns one of:
        'clear', 'blocked', 'unknown' (path exits known map)."""
        ox, oy = origin
        gx, gy = arrow["global_tip"]
        dx, dy = DIR_VECTOR[arrow["direction"]]
        cx = gx + dx * clearance
        cy = gy + dy * clearance
        mh, mw = mask.shape
        steps = 0
        while steps < max_steps:
            mx = int(round(cx - ox))
            my = int(round(cy - oy))
            if mx < 0 or my < 0 or mx >= mw or my >= mh:
                return "unknown"
            if mask[my, mx]:
                bx, by, bw, bh = arrow["global_bbox"]
                if not (bx - ox <= mx < bx - ox + bw
                        and by - oy <= my < by - oy + bh):
                    return "blocked"
            cx += dx * step
            cy += dy * step
            steps += 1
        return "clear"

    def localize_view(self, screenshot):
        """Compare a fresh screenshot against every stored view and return the
        best matching global offset plus the phase-correlation score. Used to
        find out where we actually ended up after a pan."""
        if not self.views:
            return None, 0.0
        sc_gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY).astype(np.float32)
        best_offset = None
        best_score = -1.0
        for v in self.views:
            v_gray = cv2.cvtColor(v["screenshot"], cv2.COLOR_BGR2GRAY).astype(np.float32)
            if v_gray.shape != sc_gray.shape:
                continue
            try:
                (sx, sy), response = cv2.phaseCorrelate(v_gray, sc_gray)
            except cv2.error:
                continue
            # Same convention as _compute_shift: content shifts by (-sx, -sy)
            offset = (v["offset"][0] - int(round(sx)),
                      v["offset"][1] - int(round(sy)))
            if response > best_score:
                best_score = response
                best_offset = offset
        return best_offset, float(best_score)

    def visible_arrows(self, view_offset, view_shape):
        """Return arrows whose tip is visible in the current view."""
        vx, vy = view_offset
        h, w = view_shape[:2]
        out = []
        for a in self.arrows_global:
            tx, ty = a["global_tip"]
            lx = tx - vx
            ly = ty - vy
            if 0 <= lx < w and 0 <= ly < h:
                a_view = dict(a)
                a_view["tip"] = (float(lx), float(ly))
                bx, by, bw, bh = a["global_bbox"]
                a_view["bbox"] = [int(bx - vx), int(by - vy), int(bw), int(bh)]
                out.append(a_view)
        return out

    def required_offset_for(self, arrow, view_shape, margin=80, lock_y=False):
        """Target view offset that centers the arrow on screen. If lock_y is
        True we only optimize X (game pans horizontally only); otherwise we
        also center Y (puzzle extends vertically)."""
        h, w = view_shape[:2]
        tx, ty = arrow["global_tip"]
        target_x = int(tx - w / 2)
        if lock_y:
            target_y = self.views[0]["offset"][1] if self.views else 0
        else:
            target_y = int(ty - h / 2)
        return target_x, target_y
