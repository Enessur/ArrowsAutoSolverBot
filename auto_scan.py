"""
Auto-detect arrows from a screenshot using contour analysis.

This is the foundation for the new scanner that does NOT rely on a fixed grid
or template images. It finds all dark shapes on the puzzle canvas, isolates
arrowhead-shaped tips, and reports their position and pointing direction.

Usage:
    python auto_scan.py                  # take screenshot from ADB
    python auto_scan.py --input some.png # analyze an existing image
Output:
    auto_scan_input.png   (the screenshot we worked on)
    auto_scan_binary.png  (threshold output)
    auto_scan_overlay.png (detected arrows drawn on top)
    auto_scan_arrows.json (machine-readable detection list)
"""
import argparse
import json
import os

import cv2
import numpy as np

from controller import Controller


def crop_puzzle_area(img):
    """
    Crop white puzzle canvas area by removing top header (with hearts) and
    bottom navigation. Simple heuristic: rows that are mostly white belong to
    the canvas. We trim away rows where >20 percent of pixels are dark.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    dark = (gray < 200).astype(np.uint8)
    row_density = dark.sum(axis=1) / w
    col_density = dark.sum(axis=0) / h

    threshold = 0.01
    rows_with_ink = np.where(row_density > threshold)[0]
    cols_with_ink = np.where(col_density > threshold)[0]
    if len(rows_with_ink) == 0 or len(cols_with_ink) == 0:
        return img, (0, 0)
    y1, y2 = rows_with_ink[0], rows_with_ink[-1]
    x1, x2 = cols_with_ink[0], cols_with_ink[-1]
    pad = 10
    y1 = max(0, y1 - pad)
    y2 = min(h, y2 + pad)
    x1 = max(0, x1 - pad)
    x2 = min(w, x2 + pad)
    return img[y1:y2, x1:x2].copy(), (x1, y1)


def detect_arrows(img):
    """
    Return list of arrow detections.
    Each detection has: bbox (x, y, w, h), centroid (cx, cy), direction guess.
    Direction is estimated by comparing the contour's pixel distribution along
    its principal axis: the half that is more 'concentrated' (the tip) wins.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    detections = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 80:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 6 or h < 6:
            continue
        cx = x + w / 2
        cy = y + h / 2

        # Direction guess: which quadrant has the most ink?
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [c], -1, 255, -1)
        roi = mask[y:y + h, x:x + w]
        mid_y = h // 2
        mid_x = w // 2
        top = int(roi[:mid_y, :].sum())
        bottom = int(roi[mid_y:, :].sum())
        left = int(roi[:, :mid_x].sum())
        right = int(roi[:, mid_x:].sum())

        # Aspect ratio biases the guess. A wide shape is horizontal; a tall
        # shape is vertical.
        if w > h * 1.4:
            direction = "RIGHT" if right > left else "LEFT"
            confidence = abs(right - left) / max(1, right + left)
        elif h > w * 1.4:
            direction = "DOWN" if bottom > top else "UP"
            confidence = abs(bottom - top) / max(1, top + bottom)
        else:
            best = max(("UP", top), ("DOWN", bottom),
                       ("LEFT", left), ("RIGHT", right),
                       key=lambda kv: kv[1])
            direction = best[0]
            total = top + bottom + left + right
            confidence = best[1] / max(1, total)

        detections.append({
            "bbox": [int(x), int(y), int(w), int(h)],
            "centroid": [float(cx), float(cy)],
            "area": float(area),
            "direction": direction,
            "direction_confidence": round(confidence, 3),
            "aspect_ratio": round(w / h, 2) if h else 0,
        })
    return binary, detections


def draw_overlay(img, detections):
    color_map = {
        "UP": (0, 200, 0),
        "DOWN": (0, 128, 255),
        "LEFT": (255, 128, 0),
        "RIGHT": (255, 0, 200),
    }
    overlay = img.copy()
    for i, d in enumerate(detections):
        x, y, w, h = d["bbox"]
        col = color_map.get(d["direction"], (0, 255, 255))
        cv2.rectangle(overlay, (x, y), (x + w, y + h), col, 2)
        label = f"{d['direction'][0]}{i}"
        cv2.putText(overlay, label, (x, max(0, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--input", help="Existing image to analyze instead of "
                                        "taking a fresh screenshot")
    parser.add_argument("--no-crop", action="store_true",
                        help="Skip auto puzzle-area crop")
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.input:
        screenshot = cv2.imread(args.input)
        if screenshot is None:
            print(f"Could not read {args.input}")
            return
    else:
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        controller = Controller(config)
        if not controller.is_device_connected():
            print("ADB device not connected; aborting.")
            return
        screenshot = controller.take_screenshot(save=False)
        cv2.imwrite(os.path.join(args.out_dir, "auto_scan_input.png"), screenshot)

    if args.no_crop:
        crop = screenshot
        offset = (0, 0)
    else:
        crop, offset = crop_puzzle_area(screenshot)
    cv2.imwrite(os.path.join(args.out_dir, "auto_scan_cropped.png"), crop)

    binary, detections = detect_arrows(crop)
    cv2.imwrite(os.path.join(args.out_dir, "auto_scan_binary.png"), binary)

    overlay = draw_overlay(crop, detections)
    cv2.imwrite(os.path.join(args.out_dir, "auto_scan_overlay.png"), overlay)

    # Project bboxes back to original-screenshot coordinates for tap planning
    ox, oy = int(offset[0]), int(offset[1])
    for d in detections:
        x, y, w, h = d["bbox"]
        d["bbox_screen"] = [int(x + ox), int(y + oy), int(w), int(h)]
        d["centroid_screen"] = [float(d["centroid"][0] + ox),
                                float(d["centroid"][1] + oy)]

    out_json = os.path.join(args.out_dir, "auto_scan_arrows.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(detections, f, indent=2)

    print(f"Detected {len(detections)} candidate shapes.")
    print(f"Outputs written to {args.out_dir}:")
    print("  auto_scan_input.png    (original)")
    print("  auto_scan_cropped.png  (canvas crop)")
    print("  auto_scan_binary.png   (threshold)")
    print("  auto_scan_overlay.png  (detections drawn)")
    print("  auto_scan_arrows.json  (machine-readable)")
    print("\nOpen auto_scan_overlay.png and see how many real arrows were detected")
    print("vs missed or over-segmented. That tells us where to tune next.")


if __name__ == "__main__":
    main()
