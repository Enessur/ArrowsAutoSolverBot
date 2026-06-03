import time
from enum import Enum

from solver import find_legal_moves, choose_move


class State(Enum):
    INIT = "INIT"
    CHECK_DEVICE = "CHECK_DEVICE"
    TAKE_SCREENSHOT = "TAKE_SCREENSHOT"
    NORMALIZE_VIEW = "NORMALIZE_VIEW"
    SCAN_BOARD = "SCAN_BOARD"
    SOLVE_MOVE = "SOLVE_MOVE"
    WAIT_AFTER_TAP = "WAIT_AFTER_TAP"
    LEVEL_COMPLETE = "LEVEL_COMPLETE"
    POST_LEVEL = "POST_LEVEL"
    FIND_NEXT_BUTTON = "FIND_NEXT_BUTTON"
    HANDLE_POPUP = "HANDLE_POPUP"
    RECOVERY = "RECOVERY"
    STOPPED = "STOPPED"


class StateMachine:
    def __init__(self, config, controller, scanner, ui_detector, zoom, logger):
        self.config = config
        self.controller = controller
        self.scanner = scanner
        self.ui_detector = ui_detector
        self.zoom = zoom
        self.logger = logger

        self.solver_mode = config.get("solver_mode", "smart")
        self.animation_delay = config.get("animation_delay", 0.25)
        self.target_levels = config.get("target_level_count", 1000)
        self.stop_after_failures = config.get("stop_after_failures", 3)
        self.max_scan_retries = config.get("max_scan_retries", 5)
        self.max_post_level_retries = config.get("max_post_level_retries", 5)
        self.save_debug_every_n = config.get("save_debug_every_n_levels", 10)
        self.save_debug_on_failure = config.get("save_debug_on_failure", True)

        self.state = State.INIT
        self.current_level = 0
        self.failures_in_a_row = 0
        self.prev_tap = None
        self.current_board = None
        self.current_screenshot = None
        self.scan_retries = 0
        self.post_level_retries = 0
        self.last_move_signature = None
        self.same_state_streak = 0
        self.moves_this_level = 0
        self.level_start_time = None
        self.failed_scans_this_level = 0
        self.zoom_attempts_this_level = 0
        self.once = False
        self.dry_run = False

    def run(self, once=False, dry_run=False):
        self.once = once
        self.dry_run = dry_run
        try:
            while self.state != State.STOPPED:
                self._step()
        except KeyboardInterrupt:
            print("\n[StateMachine] Interrupted by user. Stopping safely.")
            self.state = State.STOPPED
        print(f"[StateMachine] Stopped at level {self.current_level}")

    def _step(self):
        s = self.state
        try:
            if s == State.INIT:
                self._on_init()
            elif s == State.CHECK_DEVICE:
                self._on_check_device()
            elif s == State.TAKE_SCREENSHOT:
                self._on_take_screenshot()
            elif s == State.NORMALIZE_VIEW:
                self._on_normalize_view()
            elif s == State.SCAN_BOARD:
                self._on_scan_board()
            elif s == State.SOLVE_MOVE:
                self._on_solve_move()
            elif s == State.WAIT_AFTER_TAP:
                time.sleep(self.animation_delay)
                self.state = State.TAKE_SCREENSHOT
            elif s == State.LEVEL_COMPLETE:
                self._on_level_complete()
            elif s == State.POST_LEVEL:
                self._on_post_level()
            elif s == State.FIND_NEXT_BUTTON:
                self._on_find_next_button()
            elif s == State.HANDLE_POPUP:
                self.state = State.POST_LEVEL
            elif s == State.RECOVERY:
                self._on_recovery()
            else:
                self.state = State.STOPPED
        except Exception as e:
            print(f"[StateMachine] Error in state {s.value}: {e}")
            self.failures_in_a_row += 1
            if self.save_debug_on_failure and self.current_screenshot is not None:
                self.logger.save_debug_screenshot(
                    self.current_screenshot,
                    f"failure_level_{self.current_level}_state_{s.value}",
                )
            if self.failures_in_a_row >= self.stop_after_failures:
                self.state = State.STOPPED
            else:
                self.state = State.RECOVERY

    def _on_init(self):
        print("[StateMachine] Initializing")
        self.state = State.CHECK_DEVICE

    def _on_check_device(self):
        if not self.controller.is_device_connected():
            print("[StateMachine] No ADB device connected. Stopping.")
            self.state = State.STOPPED
            return
        self.current_level += 1
        self.moves_this_level = 0
        self.failed_scans_this_level = 0
        self.zoom_attempts_this_level = 0
        self.prev_tap = None
        self.level_start_time = time.time()
        print(f"[StateMachine] === Starting level {self.current_level} ===")
        self.state = State.NORMALIZE_VIEW

    def _on_normalize_view(self):
        ok = self.zoom.normalize_board_view(self.scanner)
        if not ok:
            self.zoom_attempts_this_level += 1
            print("[StateMachine] Zoom normalization could not confirm a stable board")
        self.state = State.TAKE_SCREENSHOT

    def _on_take_screenshot(self):
        self.current_screenshot = self.controller.take_screenshot()
        self.state = State.SCAN_BOARD

    def _on_scan_board(self):
        board, _, reliable = self.scanner.scan(self.current_screenshot)
        if not reliable:
            self.scan_retries += 1
            self.failed_scans_this_level += 1
            if self.scan_retries < self.max_scan_retries:
                print(f"[StateMachine] Unreliable scan "
                      f"({self.scan_retries}/{self.max_scan_retries}); retrying")
                time.sleep(self.animation_delay)
                self.state = State.TAKE_SCREENSHOT
                return
            print("[StateMachine] Scan repeatedly unreliable; checking for post-level UI")
            self.scan_retries = 0
            self.state = State.POST_LEVEL
            return
        self.scan_retries = 0
        self.current_board = board
        if board.remaining_arrow_count() == 0:
            self.state = State.LEVEL_COMPLETE
        else:
            self.state = State.SOLVE_MOVE

    def _on_solve_move(self):
        legal = find_legal_moves(self.current_board)
        if not legal:
            print("[StateMachine] No legal moves; treating level as finished/stuck")
            self.state = State.LEVEL_COMPLETE
            return
        move = choose_move(self.current_board, legal, self.prev_tap, self.solver_mode)
        x, y = self.current_board.cell_center_to_screen_position(*move)
        sig = (move, self.current_board.remaining_arrow_count())
        if sig == self.last_move_signature:
            self.same_state_streak += 1
        else:
            self.same_state_streak = 0
        self.last_move_signature = sig
        if self.same_state_streak >= 3:
            print("[StateMachine] Board did not change after repeated taps; entering recovery")
            self.same_state_streak = 0
            self.state = State.RECOVERY
            return
        print(f"[StateMachine] Level {self.current_level}, "
              f"move #{self.moves_this_level + 1}: cell {move} -> ({x}, {y})")
        if not self.dry_run:
            self.controller.tap(x, y)
        self.prev_tap = (x, y)
        self.moves_this_level += 1
        self.state = State.WAIT_AFTER_TAP

    def _on_level_complete(self):
        solve_time = time.time() - self.level_start_time if self.level_start_time else 0
        self.logger.log_level({
            "level": self.current_level,
            "moves": self.moves_this_level,
            "failed_scans": self.failed_scans_this_level,
            "zoom_attempts": self.zoom_attempts_this_level,
            "solve_time": round(solve_time, 2),
            "status": "completed",
        })
        print(f"[StateMachine] Level {self.current_level} done: "
              f"{self.moves_this_level} moves, {solve_time:.1f}s")
        if (self.save_debug_every_n
                and self.current_level % self.save_debug_every_n == 0
                and self.current_screenshot is not None):
            self.logger.save_debug_screenshot(
                self.current_screenshot, f"level_{self.current_level}_complete"
            )
        self.failures_in_a_row = 0
        self.last_move_signature = None
        self.same_state_streak = 0
        if self.once or self.current_level >= self.target_levels:
            self.state = State.STOPPED
            return
        self.state = State.POST_LEVEL

    def _on_post_level(self):
        time.sleep(self.animation_delay * 2)
        self.state = State.FIND_NEXT_BUTTON

    def _on_find_next_button(self):
        screenshot = self.controller.take_screenshot()
        self.current_screenshot = screenshot
        action = self.ui_detector.find_best_post_level_action(screenshot)
        if action is None:
            self.post_level_retries += 1
            if self.post_level_retries < self.max_post_level_retries:
                print(f"[StateMachine] No post-level button found "
                      f"({self.post_level_retries}/{self.max_post_level_retries})")
                time.sleep(self.animation_delay * 2)
                return
            print("[StateMachine] No post-level button after retries; stopping safely.")
            self.logger.save_debug_screenshot(
                screenshot, f"level_{self.current_level}_no_button"
            )
            self.logger.log_level({
                "level": self.current_level,
                "status": "stopped_no_button",
            })
            self.state = State.STOPPED
            return
        self.post_level_retries = 0
        print(f"[StateMachine] Tapping '{action['name']}' "
              f"(conf={action['confidence']:.2f}) at {action['center']}")
        if not self.dry_run:
            self.controller.tap(*action["center"])
        time.sleep(self.animation_delay * 3)
        self.state = State.CHECK_DEVICE

    def _on_recovery(self):
        print("[StateMachine] Recovery: waiting 2s and retrying")
        time.sleep(2.0)
        if self.failures_in_a_row >= self.stop_after_failures:
            print("[StateMachine] Too many failures; stopping safely.")
            self.state = State.STOPPED
        else:
            self.state = State.TAKE_SCREENSHOT
