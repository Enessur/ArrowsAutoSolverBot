"""
Template capture helper.

After calibrating board_top_left_x/y and cell_size in config.json:
1. Open a level that contains the arrow type you want to capture.
2. Run: python capture_template.py --name arrow_up --row 2 --col 3
   This crops cell (2, 3) at current calibration and saves it as
   templates/arrows/arrow_up.png.

Use it once per arrow direction (and once for blocks if present).
For UI templates (play_button, oyna_button, etc.), prefer cropping
them manually from a saved screenshot in debug/ and saving the
result to templates/ui/<name>.png.
"""
import argparse
import json
import os

import cv2

from controller import Controller


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--name", required=True,
                        help="Template name: arrow_up, arrow_down, arrow_left, arrow_right, block")
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--col", type=int, required=True)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    out_dir = args.out_dir or config.get("templates_dir", "templates/arrows")
    os.makedirs(out_dir, exist_ok=True)

    controller = Controller(config)
    screenshot = controller.take_screenshot(save=False)

    top_left_x = config["board_top_left_x"]
    top_left_y = config["board_top_left_y"]
    cell_size = config["cell_size"]
    x = top_left_x + args.col * cell_size
    y = top_left_y + args.row * cell_size
    crop = screenshot[y:y + cell_size, x:x + cell_size]
    if crop.size == 0:
        print("Empty crop. Check your calibration.")
        return

    out_path = os.path.join(out_dir, f"{args.name}.png")
    cv2.imwrite(out_path, crop)
    print(f"Saved {out_path} (size {cell_size}x{cell_size}).")
    print("Inspect the file; if it does not look like the intended icon, re-calibrate "
          "or pick a different cell.")


if __name__ == "__main__":
    main()
