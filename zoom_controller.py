import time


class ZoomController:
    """Performs zoom-out on the emulator via Windows-level Ctrl+MouseWheel
    sent with SendInput. This is the only method that works reliably with
    LDPlayer for the Arrows game (ADB pinch and pyautogui scroll are
    silently ignored).
    """

    def __init__(self, config, controller):
        self.controller = controller
        self.enabled = config.get("enable_zoom_normalization", True)

        self.window_title = config.get("emulator_window_title", "LDPlayer")
        self.zoom_steps = config.get("zoom_steps", 10)
        self.zoom_step_delay = config.get("zoom_step_delay", 0.10)
        self.x_rel = config.get("zoom_x_rel", 0.6)
        self.y_rel = config.get("zoom_y_rel", 0.6)
        self.post_zoom_delay = config.get("post_zoom_delay", 0.6)

        # Kept for backwards-compat config keys (no longer used).
        self.attempts = config.get("zoom_attempts", 2)

    def _do_ctrl_wheel(self, direction, steps):
        try:
            import win32_input
        except ImportError as e:
            print(f"[ZoomController] win32_input import failed: {e}")
            return False
        try:
            win32_input.ctrl_wheel(
                self.window_title, steps, direction=direction,
                delay=self.zoom_step_delay,
                x_rel=self.x_rel, y_rel=self.y_rel,
            )
            return True
        except Exception as e:
            print(f"[ZoomController] ctrl_wheel failed: {e}")
            return False

    def zoom_out(self, steps=None):
        if steps is None:
            steps = self.zoom_steps
        print(f"[ZoomController] zoom_out steps={steps}")
        ok = self._do_ctrl_wheel("out", steps)
        time.sleep(self.post_zoom_delay)
        return ok

    def zoom_in(self, steps=None):
        if steps is None:
            steps = self.zoom_steps
        print(f"[ZoomController] zoom_in steps={steps}")
        ok = self._do_ctrl_wheel("in", steps)
        time.sleep(self.post_zoom_delay)
        return ok

    def normalize_board_view(self, scanner=None):
        """Called at level start to make sure the full board is visible.
        Currently a fixed zoom-out. A future iteration could measure how
        much of the board is on-screen and adjust.
        """
        if not self.enabled:
            return True
        return self.zoom_out()
