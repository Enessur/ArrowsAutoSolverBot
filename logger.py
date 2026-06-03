import json
import os
import time

import cv2


class Logger:
    def __init__(self, config):
        self.debug = config.get("debug", True)
        self.save_debug_every_n = config.get("save_debug_every_n_levels", 10)
        self.save_debug_on_failure = config.get("save_debug_on_failure", True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join("logs", f"session_{timestamp}")
        self.debug_dir = os.path.join("debug", f"session_{timestamp}")
        os.makedirs(self.session_dir, exist_ok=True)
        os.makedirs(self.debug_dir, exist_ok=True)
        self.session_log_path = os.path.join(self.session_dir, "session.jsonl")
        self.summary_path = os.path.join(self.session_dir, "summary.json")
        self._levels = []
        print(f"[Logger] Session directory: {self.session_dir}")
        print(f"[Logger] Debug directory: {self.debug_dir}")

    def log_level(self, entry):
        self._levels.append(entry)
        with open(self.session_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        self._write_summary()

    def _write_summary(self):
        completed = [e for e in self._levels if e.get("status") == "completed"]
        summary = {
            "levels_attempted": len(self._levels),
            "levels_completed": len(completed),
            "total_moves": sum(e.get("moves", 0) for e in completed),
            "total_solve_time": round(sum(e.get("solve_time", 0) for e in completed), 2),
            "average_moves_per_level": (
                round(sum(e.get("moves", 0) for e in completed) / len(completed), 2)
                if completed else 0
            ),
        }
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def save_debug_screenshot(self, screenshot, name):
        path = os.path.join(self.debug_dir, f"{name}.png")
        cv2.imwrite(path, screenshot)
        print(f"[Logger] Saved debug screenshot: {path}")
        return path
