# Architecture

## Overview

Finger Portal is a single-process, real-time computer-vision toy. It reads the
webcam, detects hand landmarks, builds a polygon from thumb/index fingertips,
and applies an image filter only inside that polygon. It runs on macOS and
Windows 11 and writes nothing to disk at runtime.

## Components

| Module | Responsibility |
| --- | --- |
| `src/main.py` | CLI parsing, camera loop, filter state, key handling |
| `src/camera.py` | `cv2.VideoCapture` wrapper with platform backend fallbacks and camera probing |
| `src/hand_tracking.py` | MediaPipe Hands wrapper; returns thumb/index tips, palm centre, hand span |
| `src/gestures.py` | Clap detection state machine (no MediaPipe/OpenCV dependency) |
| `src/portal.py` | Polygon geometry, point ordering, minimum size, One Euro smoothing |
| `src/filters.py` | Filter registry, polygon mask, ROI compositing |
| `src/ui.py` | Portal outline, vertex markers, filter label, HUD |

## Data flow

1. `Camera.read()` returns a BGR frame (mirrored by default in `main`).
2. `HandTracker.process()` runs MediaPipe Hands and returns up to two
   `HandTips` (thumb tip landmark 4, index tip landmark 8).
3. All tips are passed to `PortalSmoother.update()`, which builds and smooths
   one polygon (rectangle when only one hand is visible).
4. Palm centres and hand spans feed `ClapDetector`; a clap toggles grey/rainbow.
5. `apply_to_portal()` filters the polygon's bounding-box ROI and blends it
   back using a polygon mask.
6. `ui.draw_portal()` / `draw_hud()` overlay the outline and status text.
7. `cv2.imshow()` displays the frame; `cv2.waitKey()` handles keys.

## Storage

None. No database, files, network calls, or telemetry. Configuration is
per-run via CLI flags and keyboard shortcuts.

## Platform support

- macOS: `AVFoundation` capture backend first, then OpenCV's default.
- Windows 11: `DirectShow`, then Media Foundation, then default.
- Other platforms: V4L2 where available, then default.

## Design decisions

- **MediaPipe only for landmarks.** Portal geometry, smoothing, filters,
  masking, and UI are custom code in this repo.
- **Polygon portal instead of a rectangle.** Two hands give four vertices;
  points are ordered around their centroid so the polygon cannot self-cross.
- **Adaptive smoothing.** A One Euro filter plus a small deadband gives a
  stable shape at rest without lagging behind deliberate movement.
- **Clap toggle.** Palm distance normalised by hand span, edge-triggered with a
  cooldown so one clap toggles exactly once; `--no-clap` disables it.
- **Mask compositing.** Filters are applied to the ROI and blended through a
  mask, so pixels outside the portal are untouched.
- **Local isolation.** The virtual environment lives in `.venv/` inside the
  project; nothing is installed globally.

## Failure modes

| Failure | Behavior |
| --- | --- |
| Camera busy or unavailable | `RuntimeError` with guidance; exit code 1 |
| Camera permission denied | Same as above; OS permission prompt/settings needed |
| No hands detected | Portal is cleared and hidden |
| One hand detected | Rectangle fallback from that hand's two tips |
| Fingertips off-screen | Points are clamped to the frame |
| Display unavailable | `cv2.error` caught with a readable message |
| Portal smaller than `--min-portal` | Points are scaled around the centre |
