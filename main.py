import argparse
import json
import os
import sys

from controller import Controller
from scanner import Scanner
from ui_detector import UIDetector
from zoom_controller import ZoomController
from state_machine import StateMachine
from logger import Logger


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args():
    p = argparse.ArgumentParser(description="Arrows puzzle auto-solver")
    p.add_argument("--config", default="config.json")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--once", action="store_true", help="Solve only one level then stop")
    p.add_argument("--target-levels", type=int, help="Override target level count")
    p.add_argument("--dry-run", action="store_true", help="Scan and choose moves but do not tap")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.config):
        print(f"Config not found: {args.config}")
        sys.exit(1)

    config = load_config(args.config)
    if args.debug:
        config["debug"] = True
    if args.target_levels is not None:
        config["target_level_count"] = args.target_levels

    print("[Main] Loaded config from", args.config)
    print(f"[Main] Solver mode: {config.get('solver_mode')}, "
          f"target levels: {config.get('target_level_count')}, "
          f"dry_run: {args.dry_run}, once: {args.once}")

    controller = Controller(config)
    if not controller.is_device_connected():
        print("[Main] WARNING: no ADB device detected. "
              "Run `adb devices` to verify, then check `adb_serial` in config.json.")
    scanner = Scanner(config)
    ui_detector = UIDetector(config)
    zoom = ZoomController(config, controller)
    logger = Logger(config)

    sm = StateMachine(config, controller, scanner, ui_detector, zoom, logger)
    sm.run(once=args.once, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
