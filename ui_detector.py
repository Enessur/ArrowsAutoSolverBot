import os

import cv2


BUTTON_PRIORITY = [
    "play_button",
    "oyna_button",
    "next_button",
    "continue_button",
    "claim_button",
    "no_thanks_button",
    "close_x",
    "retry_button",
]


class UIDetector:
    def __init__(self, config):
        self.templates_dir = config.get("ui_templates_dir", "templates/ui")
        self.threshold = config.get("ui_match_threshold", 0.80)
        self.templates = self._load_templates()

    def _load_templates(self):
        templates = {}
        for name in BUTTON_PRIORITY:
            path = os.path.join(self.templates_dir, f"{name}.png")
            if not os.path.exists(path):
                continue
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is not None:
                templates[name] = img
        if not templates:
            print(f"[UIDetector] WARNING: no UI templates found in {self.templates_dir}")
        else:
            print(f"[UIDetector] Loaded UI templates: {list(templates.keys())}")
        return templates

    def detect_ui_buttons(self, screenshot):
        results = []
        sh, sw = screenshot.shape[:2]
        for name, tmpl in self.templates.items():
            th, tw = tmpl.shape[:2]
            if th > sh or tw > sw:
                continue
            res = cv2.matchTemplate(screenshot, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= self.threshold:
                cx = max_loc[0] + tw // 2
                cy = max_loc[1] + th // 2
                results.append({
                    "name": name,
                    "confidence": float(max_val),
                    "center": (cx, cy),
                    "bbox": (max_loc[0], max_loc[1], tw, th),
                })
        return results

    def find_best_post_level_action(self, screenshot):
        detections = self.detect_ui_buttons(screenshot)
        by_name = {d["name"]: d for d in detections}
        for name in BUTTON_PRIORITY:
            if name in by_name:
                return by_name[name]
        return None
