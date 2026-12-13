"""Application entry point: camera -> hand tips -> portal filter -> window."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from .camera import Camera, probe_cameras
from .filters import FILTER_ALIASES, FILTER_ORDER, apply_to_portal, next_filter
from .gestures import ClapDetector
from .hand_tracking import HandTracker
from .portal import PortalSmoother
from .ui import draw_hud, draw_portal

WINDOW = "Finger Portal"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Portal filter between your thumb and index fingertip."
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=1280, help="requested capture width")
    parser.add_argument("--height", type=int, default=720, help="requested capture height")
    parser.add_argument(
        "--filter",
        default="grayscale",
        metavar="FILTER",
        help=(
            "initial filter: 1 (grey), 2 (rainbow colour) or one of "
            f"{', '.join(FILTER_ORDER)}"
        ),
    )
    parser.add_argument("--max-hands", type=int, default=2, help="max hands to detect")
    parser.add_argument(
        "--min-portal",
        type=int,
        default=40,
        help="minimum portal side in pixels",
    )
    parser.add_argument(
        "--corner-radius",
        type=int,
        default=18,
        help="portal corner rounding in pixels (0 = square)",
    )
    parser.add_argument(
        "--min-cutoff",
        type=float,
        default=0.8,
        help="smoothing cutoff in Hz; lower = more stable at rest",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.008,
        help="speed response; higher = follows fast movement more closely",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=2.0,
        help="ignore fingertip movement below this many pixels",
    )
    parser.add_argument(
        "--no-clap",
        action="store_true",
        help="disable clap-to-toggle between grey and rainbow",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="do not mirror the camera view",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="hide portal outlines and HUD",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="probe camera indexes and exit",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    if args.list_cameras:
        found = probe_cameras()
        print(f"Available camera indexes: {found if found else 'none'}")
        return 0 if found else 1

    filter_name = FILTER_ALIASES.get(args.filter, args.filter)
    if filter_name not in FILTER_ORDER:
        print(
            f"Unknown filter: {args.filter}. Use 1, 2 or one of "
            f"{', '.join(FILTER_ORDER)}.",
            file=sys.stderr,
        )
        return 2
    mirror = not args.no_mirror
    show_overlay = not args.no_overlay

    camera = Camera(index=args.camera, width=args.width, height=args.height)
    tracker = HandTracker(max_hands=args.max_hands)
    smoother = PortalSmoother(
        min_cutoff=args.min_cutoff,
        beta=args.beta,
        deadband=args.deadband,
        min_size=args.min_portal,
    )
    clap_detector = ClapDetector()

    fps = 0.0
    last_time = time.perf_counter()

    try:
        camera.open()
        while True:
            frame = camera.read()
            if frame is None:
                print("Camera stopped returning frames.", file=sys.stderr)
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            hands = tracker.process(frame)
            frame_h, frame_w = frame.shape[:2]
            now = time.perf_counter()

            # Clap once to toggle grey <-> rainbow.
            if not args.no_clap and clap_detector.update(
                [(hand.palm, hand.span) for hand in hands], now
            ):
                filter_name = "grayscale" if filter_name == "rainbow" else "rainbow"

            # One big portal: every thumb/index tip from both hands is a
            # polygon vertex, so the shape follows the fingertips.
            points = [
                point for hand in hands for point in (hand.thumb, hand.index)
            ]
            if points:
                portal = smoother.update("portal", points, frame_w, frame_h)
                apply_to_portal(
                    frame,
                    portal,
                    filter_name,
                    corner_radius=args.corner_radius,
                )
                if show_overlay:
                    label = "both hands" if len(hands) > 1 else hands[0].handedness
                    draw_portal(frame, portal, filter_name, label)
            else:
                smoother.forget("portal")

            delta = max(now - last_time, 1e-6)
            last_time = now
            fps = (1.0 / delta) if fps == 0.0 else (0.9 * fps + 0.1 * (1.0 / delta))

            if show_overlay:
                draw_hud(frame, fps, filter_name, mirror, len(hands))

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("1"):
                filter_name = "grayscale"
            elif key == ord("2"):
                filter_name = "rainbow"
            elif key == ord("t"):
                filter_name = "grayscale" if filter_name == "rainbow" else "rainbow"
            elif key == ord("f"):
                filter_name = next_filter(filter_name)
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord("h"):
                show_overlay = not show_overlay
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except cv2.error as exc:
        print(
            "OpenCV display error. Make sure a desktop session is available "
            f"and try again.\n{exc}",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()

    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
