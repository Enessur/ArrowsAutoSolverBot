"""
Calibration helper (cell-center mode).

Tahta koselerine degil HUCRE MERKEZLERINE tiklayacaksin. Cok daha kolaydir
ve birkac piksel sapma sonucu bozmaz, cunku iki noktanin arasindaki mesafe
buyuk -> turetilen cell_size cok az hata icerir.

Adimlar:
1. LDPlayer'da Arrows leveli ekranda olsun.
2. config.json icindeki "rows" ve "cols" degerlerini bu levelin gercek
   satir/sutun sayisina ayarla.
3. python calibrate.py
4. Onerilen sira:
   - 1. tik: SOL UST hucrenin (0, 0) merkezine
   - 2. tik: SAG ALT hucrenin (rows-1, cols-1) merkezine
5. Herhangi bir tusa bas -> onerilen config degerleri ekrana yazilir.

Tuslar:
  R   -> tiklamalari sifirla
  ESC -> iptal
  +/- -> buyutec yakinlastir/uzaklastir
"""
import argparse
import json

import cv2
import numpy as np

from controller import Controller


clicks_display = []
clicks_orig = []
display_scale = 1.0
mouse_pos = (0, 0)
magnifier_zoom = 4


def on_mouse(event, x, y, flags, param):
    global mouse_pos
    mouse_pos = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        ox = int(x / display_scale)
        oy = int(y / display_scale)
        clicks_display.append((x, y))
        clicks_orig.append((ox, oy))
        print(f"Click {len(clicks_orig)}: display=({x}, {y}) -> original=({ox}, {oy})")


def compute_scale(img, max_w=900, max_h=900):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    return scale


def draw_magnifier(disp, orig_img, mouse_xy, scale, zoom=4, size=180):
    mx, my = mouse_xy
    ox = int(mx / scale)
    oy = int(my / scale)
    half = size // (2 * zoom)
    h, w = orig_img.shape[:2]
    x1 = max(0, ox - half)
    y1 = max(0, oy - half)
    x2 = min(w, ox + half)
    y2 = min(h, oy + half)
    crop = orig_img[y1:y2, x1:x2]
    if crop.size == 0:
        return
    zoomed = cv2.resize(crop, (zoom * (x2 - x1), zoom * (y2 - y1)),
                        interpolation=cv2.INTER_NEAREST)
    cx = zoomed.shape[1] // 2
    cy = zoomed.shape[0] // 2
    cv2.line(zoomed, (cx - 10, cy), (cx + 10, cy), (0, 0, 255), 1)
    cv2.line(zoomed, (cx, cy - 10), (cx, cy + 10), (0, 0, 255), 1)
    dh, dw = disp.shape[:2]
    px = dw - zoomed.shape[1] - 10
    py = 10
    if px < 0 or py < 0:
        return
    if py + zoomed.shape[0] > dh:
        return
    cv2.rectangle(disp, (px - 2, py - 2),
                  (px + zoomed.shape[1] + 2, py + zoomed.shape[0] + 2),
                  (0, 255, 255), 2)
    disp[py:py + zoomed.shape[0], px:px + zoomed.shape[1]] = zoomed


def main():
    global display_scale, magnifier_zoom
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--out", default="calibration.png")
    parser.add_argument("--max-display", type=int, default=900)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    rows = config.get("rows", 7)
    cols = config.get("cols", 7)

    controller = Controller(config)
    if not controller.is_device_connected():
        print("ADB device not connected; aborting.")
        return

    print("Capturing screenshot via ADB...")
    screenshot = controller.take_screenshot(save=False)
    cv2.imwrite(args.out, screenshot)
    h, w = screenshot.shape[:2]
    print(f"Screenshot size: {w}x{h}")

    display_scale = compute_scale(screenshot, args.max_display, args.max_display)
    disp_w = int(w * display_scale)
    disp_h = int(h * display_scale)
    print(f"Display scale: {display_scale:.3f} -> window {disp_w}x{disp_h}")

    print("\n=== Instructions ===")
    print(f"Configured grid: rows={rows}, cols={cols}")
    print("CELL CENTER mode:")
    print(f"  1st click: center of TOP-LEFT cell    (row 0, col 0)")
    print(f"  2nd click: center of BOTTOM-RIGHT cell (row {rows - 1}, col {cols - 1})")
    print("Magnifier in top-right shows what is under the cursor.")
    print("Keys: any -> finish, R -> reset, ESC -> abort, +/- -> magnifier zoom\n")

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("calibrate", disp_w, disp_h)
    cv2.setMouseCallback("calibrate", on_mouse)

    while True:
        if display_scale != 1.0:
            disp = cv2.resize(screenshot, (disp_w, disp_h),
                              interpolation=cv2.INTER_AREA)
        else:
            disp = screenshot.copy()
        for i, p in enumerate(clicks_display):
            color = (0, 255, 0) if i == 0 else (0, 200, 255)
            cv2.circle(disp, p, 10, color, 2)
            cv2.line(disp, (p[0] - 14, p[1]), (p[0] + 14, p[1]), color, 1)
            cv2.line(disp, (p[0], p[1] - 14), (p[0], p[1] + 14), color, 1)
            label = "TL" if i == 0 else "BR"
            cv2.putText(disp, label, (p[0] + 12, p[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if len(clicks_display) == 2:
            cv2.line(disp, clicks_display[0], clicks_display[1], (0, 255, 0), 1)
        hint = (f"clicks {len(clicks_orig)}/2  "
                f"target: {'TL center' if len(clicks_orig) == 0 else 'BR center' if len(clicks_orig) == 1 else 'press a key'}  "
                f"rows={rows} cols={cols}")
        cv2.putText(disp, hint, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)
        draw_magnifier(disp, screenshot, mouse_pos, display_scale,
                       zoom=magnifier_zoom, size=180)
        cv2.imshow("calibrate", disp)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            print("Aborted.")
            cv2.destroyAllWindows()
            return
        if key in (ord('r'), ord('R')):
            clicks_display.clear()
            clicks_orig.clear()
            print("Clicks reset.")
            continue
        if key in (ord('+'), ord('=')):
            magnifier_zoom = min(magnifier_zoom + 1, 10)
            continue
        if key in (ord('-'), ord('_')):
            magnifier_zoom = max(magnifier_zoom - 1, 2)
            continue
        if key != 255 and len(clicks_orig) >= 2:
            break

    cv2.destroyAllWindows()

    if len(clicks_orig) < 2:
        print("Need at least 2 clicks; aborting.")
        return

    (cx1, cy1), (cx2, cy2) = clicks_orig[0], clicks_orig[1]
    if cx2 < cx1 or cy2 < cy1:
        print("Second click should be to the right and below the first one. Aborting.")
        return

    dx = cx2 - cx1
    dy = cy2 - cy1
    if cols <= 1 or rows <= 1:
        print("Need rows>=2 and cols>=2 for cell-center calibration.")
        return
    cell_w = dx / (cols - 1)
    cell_h = dy / (rows - 1)
    cell_size = round((cell_w + cell_h) / 2)

    top_left_x = round(cx1 - cell_size / 2)
    top_left_y = round(cy1 - cell_size / 2)

    print("\n=== Suggested config.json values ===")
    print(f'  "board_top_left_x": {top_left_x},')
    print(f'  "board_top_left_y": {top_left_y},')
    print(f'  "cell_size": {cell_size},')
    print(f"  // cell_w={cell_w:.1f}, cell_h={cell_h:.1f}  (rows={rows}, cols={cols})")
    if abs(cell_w - cell_h) > max(cell_w, cell_h) * 0.10:
        print("\nWARNING: cell_w and cell_h differ by more than 10%.")
        print("Most likely the configured rows/cols don't match the actual grid.")
        print("Check the puzzle: how many rows and columns does it have?")
        print("Update rows/cols in config.json and re-run.")
    else:
        print("\nLooks consistent. Paste the three lines into config.json.")


if __name__ == "__main__":
    main()
