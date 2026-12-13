# Logic

## Inputs

- Webcam frames (BGR `numpy.uint8` arrays), mirrored by default.
- CLI options: see the table at the end.
- Keyboard during run: `1` grey, `2` rainbow, `t` toggle grey/rainbow,
  `f` cycle filter, `m` mirror, `h` overlay, `q`/`Esc` quit.
- Gesture: clap both palms together to toggle grey/rainbow (`--no-clap` off).

## Hand landmarks

`HandTracker` wraps `mediapipe.solutions.hands.Hands` with up to two hands.
For each hand it returns:

- `thumb`: landmark 4, converted to pixels.
- `index`: landmark 8, converted to pixels.
- `palm`: midpoint of wrist (0) and middle MCP (9), in pixels.
- `span`: wrist-to-middle-MCP distance in pixels (hand size for clap scaling).
- `handedness` label and confidence.

Coordinates are clamped to `[0, width-1] x [0, height-1]`.

## Portal construction (`Portal.from_points`)

Input: a list of fingertip points, frame size, minimum size.

1. Clamp every point to the frame.
2. One point: duplicate it.
3. Exactly two points (one hand): use them as opposite corners of an
   axis-aligned rectangle, producing four corners.
4. Three or more points (two hands): sort by angle around the centroid
   (`atan2`), producing a non-self-crossing polygon.
5. If the bounding box is smaller than `--min-portal`, scale points around
   their centre by `(min_size - 1) / (span)` per axis (span > 1 only), then
   clamp again.

The portal's bounding box is `(min_x, min_y, max_x-min_x+1, max_y-min_y+1)`.

## Smoothing (`PortalSmoother`)

Per portal key (`"portal"`), with a timestamp per frame:

1. Build the target polygon as above.
2. **Vertex matching:** choose the rotation and winding (normal or reversed)
   of the target that minimizes squared distance to the previous points. The
   shape is unchanged; this only keeps vertex correspondence stable.
3. **Deadband:** if a coordinate moved less than `--deadband` pixels from the
   previous target, keep the previous target value. This suppresses landmark
   jitter.
4. **One Euro filter** on each coordinate:
   - `dt = t - t_prev`
   - `derivative = (value - value_prev) / dt`
   - smoothed derivative with cutoff `d_cutoff` (1 Hz)
   - `cutoff = min_cutoff + beta * |smoothed derivative|`
   - `alpha = 1 / (1 + tau / dt)` where `tau = 1 / (2*pi*cutoff)`
   - `value = alpha * value + (1 - alpha) * value_prev`
5. Round, re-apply minimum size, return `Portal`.

State is dropped for a portal when no hands are visible.

## Clap toggle (`ClapDetector`)

Inputs per frame: list of `(palm_center, hand_span)` for detected hands and a
timestamp.

1. Fewer than two hands: no clap; re-arm the detector.
2. `ratio = palm_distance / max(avg_span, 1)`.
3. If `ratio > release_ratio` (1.6), re-arm.
4. If armed, `ratio < close_ratio` (0.9) and cooldown (0.4 s) elapsed: fire
   once, disarm, record the time.

A clap toggles the filter: `grayscale` → `rainbow`, otherwise → `grayscale`.
`t` performs the same toggle manually.

## Filters

`FILTERS` is an ordered registry: `none`, `grayscale`, `sepia`, `invert`,
`cool`, `warm`, `vivid`, `rainbow`, `cartoon`, `edges`.

- `rainbow` maps brightness to hue (HSV, full saturation) for colour mode.
- `1` maps to `grayscale`, `2` maps to `rainbow` (`FILTER_ALIASES`).
- `f` cycles the registry order.
- `--filter` accepts a name or `1`/`2`.

## Masking and compositing

Given a portal:

1. Take the bounding-box ROI.
2. Filter the whole ROI.
3. Build a mask:
   - Axis-aligned rectangle with `corner_radius > 0`: rounded-rectangle mask.
   - Otherwise: fill the polygon with `cv2.fillPoly` and blur slightly for
     anti-aliasing.
4. Blend: `out = filtered * mask + original * (1 - mask)`.

Pixels outside the polygon mask are exactly the original pixels.

## Edge cases

| Case | Behavior |
| --- | --- |
| Empty point list | `ValueError` |
| Degenerate polygon (all points equal) | Mask is empty; frame unchanged |
| Minimum size larger than frame | Clamped to the full frame |
| Corner radius larger than ROI | Clamped to half the ROI side |
| Two hands with same handedness | Still merged into one polygon |
| Clap held together | Fires once; must separate to fire again |
| Clap during cooldown | Ignored |
| dt <= 0 (duplicate timestamp) | Filter returns its previous value |

## Defaults

| Option | Default |
| --- | --- |
| `--camera` | `0` |
| `--width` / `--height` | `1280` / `720` |
| `--filter` | `grayscale` |
| `--max-hands` | `2` |
| `--min-portal` | `40` |
| `--corner-radius` | `18` |
| `--min-cutoff` | `0.8` |
| `--beta` | `0.008` |
| `--deadband` | `2.0` |
| Clap toggle | on (`--no-clap` to disable) |
| Mirror | on (`--no-mirror` to disable) |
| Overlay | on (`--no-overlay` to disable) |
