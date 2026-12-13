"""Portal geometry: a polygon defined by fingertip points."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

Point = tuple[int, int]


def _clamp_point(point: Point, frame_w: int, frame_h: int) -> Point:
    x = max(0, min(int(round(point[0])), max(0, frame_w - 1)))
    y = max(0, min(int(round(point[1])), max(0, frame_h - 1)))
    return x, y


def order_points(points: list[Point]) -> list[Point]:
    """Sort points around their centroid so the polygon is not self-crossing."""
    if len(points) < 3:
        return list(points)
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def match_order(
    points: list[Point],
    previous: list[tuple[float, float]],
) -> list[Point]:
    """Pick the rotation/winding of the polygon that matches previous points.

    The polygon shape is identical for any rotation or reversed winding, but
    keeping the same vertex correspondence frame to frame avoids sudden jumps.
    """
    if not previous or len(previous) != len(points):
        return list(points)

    count = len(points)
    best = list(points)
    best_cost = math.inf
    for sequence in (list(points), list(reversed(points))):
        for shift in range(count):
            candidate = sequence[shift:] + sequence[:shift]
            cost = sum(
                (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
                for p, q in zip(candidate, previous)
            )
            if cost < best_cost:
                best_cost = cost
                best = candidate
    return best


def _ensure_min_size(
    points: list[Point],
    min_size: int,
    frame_w: int,
    frame_h: int,
) -> list[Point]:
    """Scale points around their centre until the bounding box is min_size."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    width = max(xs) - min(xs) + 1
    height = max(ys) - min(ys) + 1
    # (n - 1) pixels of span + 1 gives a bbox of n pixels.
    scale_x = max(1.0, (min_size - 1) / (width - 1)) if width > 1 else 1.0
    scale_y = max(1.0, (min_size - 1) / (height - 1)) if height > 1 else 1.0
    if scale_x == 1.0 and scale_y == 1.0:
        return points

    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    scaled = [
        (round(cx + (x - cx) * scale_x), round(cy + (y - cy) * scale_y))
        for x, y in points
    ]
    return [_clamp_point(p, frame_w, frame_h) for p in scaled]


@dataclass(frozen=True)
class Portal:
    """An ordered polygon (at least 3 points) in pixel coordinates."""

    points: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("Portal needs at least 3 points")

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        x, y = min(xs), min(ys)
        return x, y, max(xs) - x + 1, max(ys) - y + 1

    @property
    def center(self) -> tuple[int, int]:
        count = len(self.points)
        return (
            round(sum(p[0] for p in self.points) / count),
            round(sum(p[1] for p in self.points) / count),
        )

    @property
    def is_axis_aligned_rectangle(self) -> bool:
        if len(self.points) != 4:
            return False
        xs = {p[0] for p in self.points}
        ys = {p[1] for p in self.points}
        return len(xs) == 2 and len(ys) == 2

    @classmethod
    def from_points(
        cls,
        points: list[Point] | tuple[Point, ...],
        frame_w: int,
        frame_h: int,
        min_size: int = 40,
    ) -> "Portal":
        """Build a portal from fingertip points.

        One hand (2 points) becomes a rectangle. Two hands (4 points) become
        an ordered quadrilateral spanning them.
        """
        if not points:
            raise ValueError("from_points requires at least one point")

        pts = [_clamp_point(p, frame_w, frame_h) for p in points]
        if len(pts) == 1:
            pts = [pts[0], pts[0]]

        if len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            pts = [(left, top), (right, top), (right, bottom), (left, bottom)]
        else:
            pts = order_points(pts)

        pts = _ensure_min_size(pts, min_size, frame_w, frame_h)
        return cls(tuple(pts))


class OneEuroFilter:
    """Adaptive low-pass filter: stable at rest, responsive while moving.

    Based on the One Euro filter idea: the cutoff frequency rises with the
    estimated speed, so slow hand tremor is heavily smoothed while fast
    movement is followed closely.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.006,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoff frequencies must be positive")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._value: float | None = None
        self._derivative = 0.0
        self._time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, value: float, timestamp: float) -> float:
        if self._value is None or self._time is None:
            self._value = value
            self._time = timestamp
            return value

        dt = timestamp - self._time
        if dt <= 0:
            return self._value

        derivative = (value - self._value) / dt
        alpha_d = self._alpha(self.d_cutoff, dt)
        self._derivative = alpha_d * derivative + (1.0 - alpha_d) * self._derivative

        cutoff = self.min_cutoff + self.beta * abs(self._derivative)
        alpha = self._alpha(cutoff, dt)
        self._value = alpha * value + (1.0 - alpha) * self._value
        self._time = timestamp
        return self._value


class PortalSmoother:
    """Adaptive smoothing of portal points with a small jitter deadband."""

    def __init__(
        self,
        min_cutoff: float = 0.8,
        beta: float = 0.008,
        deadband: float = 2.0,
        min_size: int = 40,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.deadband = max(0.0, deadband)
        self.min_size = min_size
        self.d_cutoff = d_cutoff
        self._state: dict[str, list[tuple[float, float]]] = {}
        self._targets: dict[str, list[tuple[float, float]]] = {}
        self._filters: dict[str, list[tuple[OneEuroFilter, OneEuroFilter]]] = {}

    def keys(self) -> list[str]:
        return list(self._state)

    def forget(self, key: str) -> None:
        self._state.pop(key, None)
        self._targets.pop(key, None)
        self._filters.pop(key, None)

    def reset(self) -> None:
        self._state.clear()
        self._targets.clear()
        self._filters.clear()

    def update(
        self,
        key: str,
        points: list[Point] | tuple[Point, ...],
        frame_w: int,
        frame_h: int,
        timestamp: float | None = None,
    ) -> Portal:
        now = time.perf_counter() if timestamp is None else timestamp
        target = Portal.from_points(points, frame_w, frame_h, self.min_size)
        target_points = list(target.points)

        previous = self._state.get(key)
        previous_target = self._targets.get(key)

        if previous is not None and len(previous) == len(target_points):
            target_points = match_order(target_points, previous)

        # Ignore sub-deadband movement so tiny landmark noise cannot change
        # the polygon's size or shape.
        if previous_target is not None and len(previous_target) == len(target_points):
            target_points = [
                (
                    prev[0] if abs(p[0] - prev[0]) < self.deadband else p[0],
                    prev[1] if abs(p[1] - prev[1]) < self.deadband else p[1],
                )
                for p, prev in zip(target_points, previous_target)
            ]
        self._targets[key] = [(float(x), float(y)) for x, y in target_points]

        filters = self._filters.get(key)
        if filters is None or len(filters) != len(target_points):
            filters = [
                (
                    OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
                    OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
                )
                for _ in target_points
            ]
            self._filters[key] = filters

        smoothed = [
            (filter_x.filter(x, now), filter_y.filter(y, now))
            for (x, y), (filter_x, filter_y) in zip(target_points, filters)
        ]
        self._state[key] = smoothed

        pts = [(round(x), round(y)) for x, y in smoothed]
        pts = _ensure_min_size(pts, self.min_size, frame_w, frame_h)
        return Portal(tuple(pts))
