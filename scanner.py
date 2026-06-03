import os

import cv2

from board import Board, Cell


TEMPLATE_MAP = {
    Cell.UP: "arrow_up.png",
    Cell.DOWN: "arrow_down.png",
    Cell.LEFT: "arrow_left.png",
    Cell.RIGHT: "arrow_right.png",
    Cell.BLOCK: "block.png",
}


class Scanner:
    def __init__(self, config):
        self.rows = config["rows"]
        self.cols = config["cols"]
        self.top_left_x = config["board_top_left_x"]
        self.top_left_y = config["board_top_left_y"]
        self.cell_size = config["cell_size"]
        self.match_threshold = config.get("match_threshold", 0.75)
        self.templates_dir = config.get("templates_dir", "templates/arrows")
        self.debug = config.get("debug", False)
        self.debug_dir = config.get("debug_dir", "debug")
        self.templates = self._load_templates()
        if self.debug:
            os.makedirs(self.debug_dir, exist_ok=True)

    def _load_templates(self):
        templates = {}
        for cell, fname in TEMPLATE_MAP.items():
            path = os.path.join(self.templates_dir, fname)
            if not os.path.exists(path):
                continue
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if img.shape[0] != self.cell_size or img.shape[1] != self.cell_size:
                img = cv2.resize(img, (self.cell_size, self.cell_size))
            templates[cell] = img
        if not templates:
            print(f"[Scanner] WARNING: no templates found in {self.templates_dir}. "
                  f"Scanner cannot classify cells until you add them.")
        else:
            print(f"[Scanner] Loaded templates: {[c.name for c in templates.keys()]}")
        return templates

    def _crop_cell(self, screenshot, r, c):
        x = self.top_left_x + c * self.cell_size
        y = self.top_left_y + r * self.cell_size
        h, w = screenshot.shape[:2]
        if y < 0 or x < 0 or y + self.cell_size > h or x + self.cell_size > w:
            return None
        return screenshot[y:y + self.cell_size, x:x + self.cell_size].copy()

    def _classify_cell(self, cell_img):
        if cell_img is None or cell_img.size == 0:
            return Cell.EMPTY, 0.0
        best_cell, best_score = Cell.EMPTY, 0.0
        for cell, tmpl in self.templates.items():
            if cell_img.shape != tmpl.shape:
                continue
            res = cv2.matchTemplate(cell_img, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
            if score > best_score:
                best_score = score
                best_cell = cell
        if best_score < self.match_threshold:
            return Cell.EMPTY, best_score
        return best_cell, best_score

    def scan(self, screenshot):
        board = Board(self.rows, self.cols, self.top_left_x, self.top_left_y, self.cell_size)
        confidences = [[0.0] * self.cols for _ in range(self.rows)]

        if not self.templates:
            if self.debug:
                self._save_debug(screenshot, board, confidences)
            return board, confidences, False

        low_conf = 0
        for r in range(self.rows):
            for c in range(self.cols):
                crop = self._crop_cell(screenshot, r, c)
                if crop is None:
                    low_conf += 1
                    continue
                cell, score = self._classify_cell(crop)
                board.set(r, c, cell)
                confidences[r][c] = score
                if cell != Cell.EMPTY and score < self.match_threshold:
                    low_conf += 1

        if self.debug:
            self._save_debug(screenshot, board, confidences)

        reliable = low_conf == 0
        return board, confidences, reliable

    def _save_debug(self, screenshot, board, confidences):
        overlay = screenshot.copy()
        for r in range(self.rows):
            for c in range(self.cols):
                x = self.top_left_x + c * self.cell_size
                y = self.top_left_y + r * self.cell_size
                cv2.rectangle(
                    overlay, (x, y),
                    (x + self.cell_size, y + self.cell_size),
                    (0, 255, 0), 1,
                )
                cv2.putText(
                    overlay, board.get(r, c).value,
                    (x + 4, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
                )
                cv2.putText(
                    overlay, f"{confidences[r][c]:.2f}",
                    (x + 4, y + self.cell_size - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1,
                )
        cv2.imwrite(os.path.join(self.debug_dir, "board_overlay.png"), overlay)
