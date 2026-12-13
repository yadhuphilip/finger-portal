"""Gesture logic that does not depend on MediaPipe or OpenCV."""

from __future__ import annotations

import math
from typing import Sequence

Point = tuple[int, int]


class ClapDetector:
    """Edge-triggered clap detection from two palm centres.

    Each hand is ``(palm_center, hand_span)``. Distances are normalised by the
    average hand span so the gesture works near and far from the camera.

    A clap fires once when the palms get closer than ``close_ratio``; the
    detector disarms until the hands separate beyond ``release_ratio`` and a
    ``cooldown`` has elapsed. This prevents a single clap from toggling twice.
    """

    def __init__(
        self,
        close_ratio: float = 0.9,
        release_ratio: float = 1.6,
        cooldown: float = 0.4,
    ) -> None:
        if close_ratio <= 0:
            raise ValueError("close_ratio must be positive")
        if release_ratio <= close_ratio:
            raise ValueError("release_ratio must be greater than close_ratio")
        if cooldown < 0:
            raise ValueError("cooldown must be non-negative")
        self.close_ratio = close_ratio
        self.release_ratio = release_ratio
        self.cooldown = cooldown
        self._armed = True
        self._last_clap = -math.inf

    @property
    def armed(self) -> bool:
        return self._armed

    def update(self, hands: Sequence[tuple[Point, float]], timestamp: float) -> bool:
        """Return True exactly once per detected clap."""
        if len(hands) < 2:
            # Losing the hands re-arms the gesture for the next clap.
            self._armed = True
            return False

        (p1, span1), (p2, span2) = hands[0], hands[1]
        distance = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        scale = max((span1 + span2) / 2.0, 1.0)
        ratio = distance / scale

        if ratio > self.release_ratio:
            self._armed = True

        if (
            self._armed
            and ratio < self.close_ratio
            and timestamp - self._last_clap >= self.cooldown
        ):
            self._armed = False
            self._last_clap = timestamp
            return True
        return False
