"""
Low-level Windows input via SendInput + window focus via SetForegroundWindow.
Used to drive LDPlayer Ctrl+MouseWheel reliably when pyautogui synthetic
events get ignored by emulator key-state checks.
"""
import ctypes
import time
from ctypes import wintypes


user32 = ctypes.WinDLL("user32", use_last_error=True)

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_MOVE_ABSOLUTE = 0x8001
WHEEL_DELTA = 120
VK_CONTROL = 0x11
VK_END = 0x23
VK_ESCAPE = 0x1B
VK_F12 = 0x7B

SW_RESTORE = 9


def is_key_pressed_global(vk_code):
    """GetAsyncKeyState: returns True if the key is currently held, regardless
    of which window has focus. Works even when LDPlayer has stolen focus."""
    return bool(user32.GetAsyncKeyState(vk_code) & 0x8000)


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", INPUT_UNION)]


def _send(*inputs):
    n = len(inputs)
    arr = (INPUT * n)(*inputs)
    sent = user32.SendInput(n, ctypes.byref(arr), ctypes.sizeof(INPUT))
    if sent != n:
        err = ctypes.get_last_error()
        raise OSError(f"SendInput sent {sent}/{n}, last_error={err}")


def key_down(vk):
    ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=None)
    _send(INPUT(type=INPUT_KEYBOARD, union=INPUT_UNION(ki=ki)))


def key_up(vk):
    ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP,
                    time=0, dwExtraInfo=None)
    _send(INPUT(type=INPUT_KEYBOARD, union=INPUT_UNION(ki=ki)))


def mouse_wheel(delta_steps):
    mi = MOUSEINPUT(dx=0, dy=0,
                    mouseData=delta_steps * WHEEL_DELTA,
                    dwFlags=MOUSEEVENTF_WHEEL,
                    time=0, dwExtraInfo=None)
    _send(INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=mi)))


MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


def mouse_left_down():
    mi = MOUSEINPUT(dx=0, dy=0, mouseData=0,
                    dwFlags=MOUSEEVENTF_LEFTDOWN,
                    time=0, dwExtraInfo=None)
    _send(INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=mi)))


def mouse_left_up():
    mi = MOUSEINPUT(dx=0, dy=0, mouseData=0,
                    dwFlags=MOUSEEVENTF_LEFTUP,
                    time=0, dwExtraInfo=None)
    _send(INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=mi)))


def mouse_drag(x1, y1, x2, y2, duration_ms=600, steps=30,
               settle_ms=180):
    """Real mouse drag via SendInput. Moves to start, presses left, moves
    smoothly to end with ease-out (decelerating) profile so the touch
    "stops" before release — prevents the game from treating it as a fling
    that keeps scrolling after we let go. Holds at the final position for
    `settle_ms` before releasing the button."""
    mouse_move_to(x1, y1)
    time.sleep(0.05)
    mouse_left_down()
    time.sleep(0.05)
    per_step = duration_ms / 1000.0 / max(1, steps)
    for i in range(1, steps + 1):
        t = i / steps
        # Ease-out cubic: starts fast, ends with velocity ~ 0.
        t_eased = 1 - (1 - t) ** 3
        xi = int(x1 + (x2 - x1) * t_eased)
        yi = int(y1 + (y2 - y1) * t_eased)
        mouse_move_to(xi, yi)
        time.sleep(per_step)
    # Hold the final position briefly so the game registers a STOPPED touch
    # (drag) rather than a moving touch at release (fling). Multiple tiny
    # mouse_move_to keeps the event stream alive at zero velocity.
    hold_steps = 6
    hold_each = settle_ms / 1000.0 / hold_steps
    for _ in range(hold_steps):
        mouse_move_to(x2, y2)
        time.sleep(hold_each)
    mouse_left_up()


def mouse_pan(window_title, direction, distance_ratio=0.55, duration_ms=600):
    """Click-and-drag inside the emulator window to pan the puzzle.
    direction='right' brings off-screen right content into view (drags from
    right side toward the left)."""
    matches = find_window(window_title)
    if not matches:
        raise RuntimeError(f"window '{window_title}' not found")
    hwnd, _ = matches[0]
    left, top, right, bottom = get_window_rect(hwnd)
    w, h = right - left, bottom - top
    # Vertical anchor: 45% down (centered-ish, away from bottom UI)
    y = top + int(h * 0.45)
    half = int(w * distance_ratio / 2)
    cx = left + w // 2
    if direction == "right":
        x1, x2 = cx + half, cx - half
    elif direction == "left":
        x1, x2 = cx - half, cx + half
    elif direction == "up":
        x = cx
        y1 = top + int(h * 0.30)
        y2 = top + int(h * 0.30) + int(h * distance_ratio)
        force_foreground(hwnd)
        mouse_drag(x, y1, x, y2, duration_ms)
        return
    elif direction == "down":
        x = cx
        y1 = top + int(h * 0.60)
        y2 = top + int(h * 0.60) - int(h * distance_ratio)
        force_foreground(hwnd)
        mouse_drag(x, y1, x, y2, duration_ms)
        return
    else:
        return
    force_foreground(hwnd)
    mouse_drag(x1, y, x2, y, duration_ms)


def mouse_move_to(x, y):
    # MOUSEEVENTF_MOVE_ABSOLUTE uses normalized screen coords 0..65535.
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)
    nx = int(x * 65535 / max(1, screen_w - 1))
    ny = int(y * 65535 / max(1, screen_h - 1))
    mi = MOUSEINPUT(dx=nx, dy=ny, mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE_ABSOLUTE,
                    time=0, dwExtraInfo=None)
    _send(INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=mi)))


def find_window(title_substring):
    """Return list of (hwnd, title) for visible top-level windows whose
    title contains title_substring (case-insensitive)."""
    title_substring = title_substring.lower()
    results = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length == 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if title_substring in title.lower():
            results.append((hwnd, title))
        return True

    user32.EnumWindows(cb, 0)
    return results


def get_window_rect(hwnd):
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right, rect.bottom


VK_MENU = 0x12  # Alt key


def force_foreground(hwnd):
    """Bring window to foreground reliably, bypassing Windows' restrictions.
    Uses the Alt-tap trick: Windows considers Alt presses as user activity
    and lifts the SetForegroundWindow restriction for the next call."""
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    # Alt tap: provides 'user input' that unlocks SetForegroundWindow.
    try:
        key_down(VK_MENU)
        key_up(VK_MENU)
    except Exception:
        pass
    fg = user32.GetForegroundWindow()
    cur_thread = ctypes.windll.kernel32.GetCurrentThreadId()
    fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    if fg_thread and fg_thread != cur_thread:
        user32.AttachThreadInput(cur_thread, fg_thread, True)
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            user32.AttachThreadInput(cur_thread, fg_thread, False)
    else:
        user32.SetForegroundWindow(hwnd)
    time.sleep(0.15)
    return user32.GetForegroundWindow() == hwnd


def ctrl_wheel(window_title, steps, direction="out", delay=0.12,
               x_rel=0.5, y_rel=0.5):
    """Focus the window, move mouse to a point inside the window (relative
    position x_rel, y_rel both in 0.0-1.0), send Ctrl+Wheel multiple times.
    direction='out' scrolls wheel DOWN (negative delta).

    x_rel < 0.5 = mouse more to the left; y_rel < 0.5 = mouse more to the top.
    Useful for compensating LDPlayer's right toolbar and top tab bar so the
    zoom is centered on the actual game canvas instead of the window center.
    """
    matches = find_window(window_title)
    if not matches:
        raise RuntimeError(f"No visible window matching '{window_title}'")
    hwnd, title = matches[0]
    left, top, right, bottom = get_window_rect(hwnd)
    width = right - left
    height = bottom - top
    cx = left + int(width * x_rel)
    cy = top + int(height * y_rel)

    print(f"  window: '{title}' rect=({left},{top},{right},{bottom}) "
          f"size={width}x{height}")
    print(f"  cursor: ({cx},{cy})  x_rel={x_rel:.2f} y_rel={y_rel:.2f}")
    ok = force_foreground(hwnd)
    print(f"  force_foreground -> {'ok' if ok else 'not foreground'}")
    mouse_move_to(cx, cy)
    time.sleep(0.1)

    sign = -1 if direction == "out" else 1
    key_down(VK_CONTROL)
    try:
        for i in range(steps):
            mouse_wheel(sign)
            time.sleep(delay)
    finally:
        key_up(VK_CONTROL)
    return hwnd, (cx, cy)
